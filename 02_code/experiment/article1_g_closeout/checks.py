"""Substantive acceptance tests. Each PASS is computed from an actual condition."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import (
    CODE_VERSION, F05_FORBIDDEN_C0, F05_FORBIDDEN_SHAM, F05_PANELS, F05_SHAM_C0_REGRESSION,
)
from experiment.article1_g_closeout.f05_match import match_sham_row, regression_c0
from experiment.article1_g_closeout.paths import is_absolute_active_path, resolve_trace


def _test(name, ok, expected, actual, source, tol="", keys=None):
    return {"test": name, "status": "PASS" if bool(ok) else "FAIL", "expected": expected,
            "actual": actual, "source": source, "tolerance": tol, "problem_keys": keys or []}


def _read_json(p: Path):
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def scan_path_columns(run: Path) -> tuple[list[dict], list[str], list[str]]:
    """Scan every CSV under the run for columns that look like file references."""
    abs_hits, missing, inventory_refs = [], [], set()
    pathish = re.compile(r"(path|trace|file|npz)$", re.I)
    for csvp in run.rglob("*.csv"):
        if "__pycache__" in csvp.parts:
            continue
        try:
            rel = csvp.relative_to(run).as_posix()
        except ValueError:
            continue
        if rel.startswith("02_code/"):
            continue
        if rel.endswith("npz_inventory.csv") or csvp.name == "npz_inventory.csv":
            # Inventory is a derived list, not evidence that an NPZ was used.
            continue
        try:
            with csvp.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames:
                    continue
                cols = [c for c in reader.fieldnames if pathish.search(c or "") or c in
                        ("trace", "cycles_path", "source_file")]
                if not cols:
                    continue
                for i, row in enumerate(reader):
                    for c in cols:
                        val = (row.get(c) or "").strip()
                        if not val or val.lower() in ("nan", "none", ""):
                            continue
                        rec = {"csv": rel, "column": c, "row": i, "value": val[:240]}
                        if is_absolute_active_path(val):
                            abs_hits.append(rec)
                        if c == "cycles_path":
                            # non-empty must resolve to an existing file inside the run
                            if resolve_trace(run, val) is None:
                                missing.append(f"{rel}:{c}:{val[:80]}")
                        elif any(tok in val.replace("\\", "/") for tok in ("traces/", ".npz", ".json")):
                            inventory_refs.add(val.replace("\\", "/"))
                            if "traces/" in val.replace("\\", "/") or val.endswith(".npz"):
                                if resolve_trace(run, val) is None and not is_absolute_active_path(val):
                                    missing.append(f"{rel}:{c}:{val[:80]}")
        except Exception as exc:
            missing.append(f"{rel}:read_error:{exc}")
    return abs_hits, missing, sorted(inventory_refs)


def check_f05(run: Path) -> list[dict]:
    tests = []
    proto_p = run / "06_statistics" / "switch_protocol.csv"
    man_p = run / "figure_data" / "figF05_plot_manifest.json"
    data_p = run / "figure_data" / "figF05_plot_data.csv"
    if not proto_p.exists():
        return [_test("F05_protocol_present", False, True, False, "switch_protocol.csv")]
    proto = pd.read_csv(proto_p)
    expected_sham = {
        "boundary_fwd": ("sham_42_42", (42.0, 42.0), (2.1, 2.1)),
        "fixsig_fwd": ("fixsig_sham_42", (42.0, 42.0), (1.8, 1.8)),
        "onset_fwd": ("sham_20_20", (20.0, 20.0), (1.0, 1.0)),
        "sym_asym_ef_fwd": ("sham_50_190", (50.0, 190.0), (2.5, 9.5)),
    }
    for panel, (sham, J, sig) in expected_sham.items():
        info = match_sham_row(proto, panel)
        ok = (info["available"] and info["sham_pair"] == sham
              and np.isclose(info["i_flex_1"], J[0]) and np.isclose(info["i_ext_1"], J[1])
              and np.isclose(info["sigma_flex_1"], sig[0]) and np.isclose(info["sigma_ext_1"], sig[1]))
        tests.append(_test(f"F05_protocol_sham_{panel}", ok, sham, info.get("sham_pair"),
                           "switch_protocol.csv + match_sham_row"))
    if not man_p.exists() or not data_p.exists():
        tests.append(_test("F05_plot_artifacts", False, "manifest+plot_data", "missing",
                           "figure_data/figF05_plot_*"))
        return tests
    man = _read_json(man_p)
    plot = pd.read_csv(data_p)
    panels = man.get("panels") or []
    tests.append(_test("F05_manifest_four_panels", len(panels) >= 4, 4, len(panels), str(man_p)))
    for panel in F05_PANELS:
        meta = next((m for m in panels if m.get("panel_id") == panel), None)
        exp_sham = expected_sham[panel][0]
        got = (meta or {}).get("sham")
        tests.append(_test(f"F05_manifest_sham_{panel}", got == exp_sham, exp_sham, got,
                           "figF05_plot_manifest.json"))
        g = plot[(plot.panel_id == panel) & (plot.series_role == "sham_end") & (plot.metric == "C")]
        srcs = sorted(set(g.source_transition.astype(str))) if len(g) else []
        tests.append(_test(f"F05_plotdata_sham_{panel}", srcs == [exp_sham], [exp_sham], srcs,
                           "figF05_plot_data.csv"))
        cyc = plot[(plot.panel_id == panel) & (plot.series_role == "switch") & (plot.metric == "C")]
        if len(cyc):
            cycles = sorted(int(x) for x in cyc.cycle_index.unique())
            tests.append(_test(f"F05_cycles_0_11_{panel}", cycles == list(range(12)), list(range(12)),
                               cycles, "figF05_plot_data.csv"))
            ns = [int(x) for x in cyc.n_runs.tolist()]
            tests.append(_test(f"F05_n_full_sample_{panel}", len(set(ns)) == 1 and ns[0] > 0,
                               "constant n on 0-11", ns[:4], "figF05_plot_data.csv"))
            bands_p = run / "06_statistics" / "switch_cycle_bands.csv"
            if bands_p.exists():
                bands = pd.read_csv(bands_p)
                mism = []
                for _, r in cyc.iterrows():
                    h = bands[(bands.transition.astype(str) == panel) & (bands.control_type.astype(str) == "switch")
                              & (bands.metric.astype(str) == "C") & (bands.cycle_index == int(r.cycle_index))]
                    if h.empty:
                        mism.append({"cycle": int(r.cycle_index), "reason": "missing_band"})
                        continue
                    if abs(float(r["median"]) - float(h.iloc[0]["median"])) > 1e-9:
                        mism.append({"cycle": int(r.cycle_index), "plot": float(r["median"]),
                                     "band": float(h.iloc[0]["median"])})
                tests.append(_test(f"F05_cycle_medians_{panel}", len(mism) == 0, 0, len(mism),
                                   "figF05_plot_data vs switch_cycle_bands", keys=mism[:8]))
    forb = plot[(plot.series_role == "sham_end") & (
        (plot.source_transition.astype(str) == F05_FORBIDDEN_SHAM)
        | ((plot.metric == "C") & (plot.cycle_index == 0) & ((plot["median"] - F05_FORBIDDEN_C0).abs() < 5e-5))
    )]
    tests.append(_test("F05_no_sham_120_120", forb.empty, 0, int(len(forb)),
                       "figF05_plot_data.csv sham_end"))
    for row in regression_c0(plot):
        tests.append(_test(f"F05_regression_C0_{row['panel_id']}", row["ok"],
                           row["expected"], row.get("actual"),
                           "figF05_plot_data.csv cycle0 sham C", tol="5e-5"))
    return tests


def check_f02(run: Path) -> list[dict]:
    tests = []
    p = run / "figure_data" / "figF02_diag.csv"
    if not p.exists():
        p = run / "07_figure_source_data" / "figF02_diag.csv"
    if not p.exists():
        return [_test("F02_plot_data", False, True, False, "figF02_diag.csv")]
    g = pd.read_csv(p)
    tests.append(_test("F02_has_dt_confirmed", "dt_confirmed" in g.columns, True,
                       "dt_confirmed" in g.columns, "figF02_diag.csv"))
    tests.append(_test("F02_has_segment_id", "line_segment_id" in g.columns, True,
                       "line_segment_id" in g.columns, "figF02_diag.csv"))
    illegal = []
    if "line_segment_id" in g.columns:
        conn_col = "connected" if "connected" in g.columns else "dt_confirmed"
        connected = g[pd.to_numeric(g[conn_col], errors="coerce").fillna(0).astype(int) == 1]
        for sid, sg in connected.groupby("line_segment_id"):
            xs = [float(x) for x in sg["i_flex"].tolist()]
            if any(x <= 37.5 for x in xs) and any(x >= 41.5 for x in xs):
                illegal.append(str(sid))
            if any(37.5 < x < 41.5 for x in xs) and pd.to_numeric(sg.get("dt_confirmed", 0), errors="coerce").fillna(0).max() == 1:
                illegal.append(f"{sid}_through_38_41")
    tests.append(_test("F02_no_join_37_to_42", len(illegal) == 0, 0, illegal,
                       "figF02_diag.csv line_segment_id"))
    from experiment.article1_g_closeout.f02_status import load_production_relative_status, lookup
    st = load_production_relative_status(run)
    bad_credit = []
    for j in sorted(set(float(x) for x in g.i_flex.tolist())):
        inf = lookup(st, j)
        rows = g[np.isclose(g.i_flex, j)]
        flagged = int(pd.to_numeric(rows["dt_confirmed"], errors="coerce").fillna(0).max()) if len(rows) else 0
        if flagged == 1 and inf["dt_confirmed"] != 1:
            bad_credit.append({"J": j, "plot": flagged, "table": inf["overall"], "source": inf["check_source"]})
        if inf["dt_confirmed"] == 1 and flagged != 1:
            bad_credit.append({"J": j, "plot": flagged, "table": inf["overall"], "mismatch": "table_pass_plot_unmarked"})
    tests.append(_test("F02_confirmed_only_from_status_table", len(bad_credit) == 0, 0, len(bad_credit),
                       "figF02_diag.csv ⨝ dt_f02_status/dt_choice", keys=bad_credit[:12]))
    for j in (38.0, 39.0, 40.0, 41.0):
        rows = g[np.isclose(g.i_flex, j)]
        flagged = int(pd.to_numeric(rows["dt_confirmed"], errors="coerce").fillna(0).max()) if len(rows) else 0
        tests.append(_test(f"F02_J{j:g}_not_confirmed", flagged == 0, 0, flagged, "figF02_diag.csv"))
    return tests


def check_holm(run: Path) -> list[dict]:
    tests = []
    p = run / "06_statistics" / "switch_early_contrasts.csv"
    if not p.exists():
        return [_test("holm_table", False, True, False, "switch_early_contrasts.csv")]
    c = pd.read_csv(p)
    need = ["protocol", "holm_family", "family_n", "p_unadj", "p_holm", "status"]
    tests.append(_test("holm_columns", set(need) <= set(c.columns), need, list(c.columns),
                       "switch_early_contrasts.csv"))
    # N/A rows must not have p_holm = 1 from p=1 substitution
    na = c[c.status.astype(str).str.upper() == "N/A"] if "status" in c.columns else c.iloc[0:0]
    if len(na):
        bad = na[pd.to_numeric(na.p_unadj, errors="coerce").fillna(-1).eq(1.0)]
        tests.append(_test("holm_NA_not_p1", bad.empty, 0, int(len(bad)),
                           "undefined p not replaced by 1"))
    fam = c[c.holm_family.astype(str) == "current_only_fixed_sigma"] if "holm_family" in c.columns else c.iloc[0:0]
    tests.append(_test("holm_fixsig_family_n2", (len(fam) == 2 and int(fam.family_n.iloc[0]) == 2) if len(fam) else False,
                       2, int(fam.family_n.iloc[0]) if len(fam) else 0, "current_only_fixed_sigma"))
    def _row(pair):
        h = c[c.pair.astype(str) == pair]
        return h.iloc[0] if len(h) else None
    fwd, rev = _row("fixsig_fwd"), _row("fixsig_rev")
    if fwd is not None:
        ph = float(fwd["p_holm"])
        tests.append(_test("holm_fixsig_fwd", abs(ph - 0.0007864) < 5e-7, 0.0007864, ph,
                           "switch_early_contrasts.csv", tol="5e-7"))
    if rev is not None:
        ph = float(rev["p_holm"])
        tests.append(_test("holm_fixsig_rev", abs(ph - 0.00007922) < 5e-7, 0.00007922, ph,
                           "switch_early_contrasts.csv", tol="5e-7"))
    rel = c[c.holm_family.astype(str) == "relative_noise"] if "holm_family" in c.columns else c.iloc[0:0]
    if len(rel):
        defined = rel[pd.to_numeric(rel.p_unadj, errors="coerce").notna()]
        tests.append(_test("holm_relative_family_excludes_NA",
                           int(rel.family_n.iloc[0]) == len(defined),
                           len(defined), int(rel.family_n.iloc[0]),
                           "relative_noise family_n"))
    return tests


def check_text_claims(run: Path) -> list[dict]:
    tests = []
    files = []
    for rel in ("10_manuscript/results_section.md", "10_manuscript/figure_captions.md",
                "10_manuscript/changes_and_claims.md"):
        p = run / rel
        if p.exists():
            files.append((rel, p.read_text(encoding="utf-8")))
    blob = "\n".join(t for _, t in files)
    tests.append(_test("text_7520_trajectories_not_independent_realizations",
                       ("7520 trajectories in 232" in blob) and ("7520 independent realizations" not in blob),
                       "7520 trajectories in 232 measured points",
                       "independent realizations" if "7520 independent realizations" in blob else
                       ("missing trajectories phrase" if "7520 trajectories in 232" not in blob else "ok"),
                       "results+captions+changes"))
    tests.append(_test("text_seed_reuse", "seed" in blob.lower() and "reus" in blob.lower(),
                       "seed reuse across conditions", "present" if "reus" in blob.lower() else "missing",
                       "results+captions+changes"))
    current_only_hits = []
    for m in re.finditer(r"numerically (proven|confirmed) current-only", blob, re.I):
        window = blob[max(0, m.start() - 100): m.end() + 80].lower()
        if any(w in window for w in ("forbidden", "not allowed", "claim_allowed=false", "is not", "not made")):
            continue
        current_only_hits.append(blob[m.start():m.end()])
    tests.append(_test("text_no_current_only_proven", len(current_only_hits) == 0, [],
                       current_only_hits, "results+captions+changes"))
    # Positive forbidden claims (allow explicit exclusion sentences)
    forb_pat = [
        (r"\bbifurcation\b", "bifurcation"),
        (r"settle time", "settle time"),
    ]
    hits = []
    low = blob.lower()
    for pat, name in forb_pat:
        for m in re.finditer(pat, blob, re.I):
            window = blob[max(0, m.start()-80): m.end()+80].lower()
            if any(w in window for w in ("not ", "omitted", "not used", "no exact", "are not", "without ")):
                continue
            hits.append(name)
    tests.append(_test("no_forbidden_main_claims", len(hits) == 0, [], hits,
                       "results+captions+changes"))
    # missing expected sham numbers in captions/results is not required; F05 plot data is the source
    cells_p = run / "05_processed" / "map_cells.csv"
    res_p = run / "10_manuscript" / "results_section.md"
    if cells_p.exists() and res_p.exists():
        cells = pd.read_csv(cells_p)
        txt = res_p.read_text(encoding="utf-8")
        r36 = cells[np.isclose(cells.i_flex, 36) & np.isclose(cells.i_ext, 36)]
        if len(r36):
            fv = float(r36.iloc[0].freq_median)
            m = re.search(r"from ([0-9]+\.[0-9]+) Hz to", txt)
            ok = bool(m) and abs(float(m.group(1)) - round(fv, 2)) <= 0.005 + 1e-9
            tests.append(_test("text_vs_table_freq36", ok, round(fv, 2),
                               m.group(1) if m else "NUMBER_MISSING",
                               "results_section vs map_cells"))
            if not m:
                tests[-1]["status"] = "FAIL"
    return tests


def check_paths_and_npz(run: Path) -> list[dict]:
    tests = []
    abs_hits, missing, refs = scan_path_columns(run)
    tests.append(_test("no_absolute_active_paths", len(abs_hits) == 0, 0, len(abs_hits),
                       "all CSV path-like columns", keys=[h["value"] for h in abs_hits[:12]]))
    tests.append(_test("active_paths_resolve", len(missing) == 0, 0, len(missing),
                       "all CSV path-like columns", keys=missing[:12]))
    inv_p = run / "11_reproducibility" / "npz_inventory.csv"
    if inv_p.exists():
        inv = pd.read_csv(inv_p)
        tests.append(_test("npz_inventory_present", len(inv) > 0, ">0", len(inv), str(inv_p)))
        if "status" in inv.columns:
            unknown = inv[~inv.status.isin(["used", "unused_source_material"])]
            tests.append(_test("npz_inventory_status", unknown.empty, 0, int(len(unknown)),
                               "npz_inventory.csv status"))
            used_inv = set(inv.loc[inv.status == "used", "npz"].astype(str).str.replace("\\", "/", regex=False))
            used_csv = set()
            for r in refs:
                s = str(r).replace("\\", "/")
                if "traces/" in s:
                    used_csv.add("traces/" + s.split("traces/", 1)[1])
                elif s.startswith("traces/"):
                    used_csv.add(s)
            extra = sorted(used_inv - used_csv)
            tests.append(_test("npz_inventory_not_self_referential", len(extra) == 0, 0, len(extra),
                               "used rows must appear in CSV path columns other than npz_inventory.csv",
                               keys=extra[:12]))
            unused = inv[inv.status == "unused_source_material"]
            tests.append(_test("npz_inventory_has_unused_documented",
                               len(unused) > 0 or len(inv) == 0, ">0 unused if any unreferenced",
                               int(len(unused)), "npz_inventory.csv"))
    else:
        tests.append(_test("npz_inventory_present", False, True, False, "11_reproducibility/npz_inventory.csv"))
    return tests


def check_manifest(run: Path, manifest_path: Path | None) -> list[dict]:
    tests = []
    if manifest_path is None:
        parent = run.parent
        cand = parent / f"{run.name}_release_manifest.json"
        manifest_path = cand if cand.exists() else None
    if manifest_path is None or not Path(manifest_path).exists():
        tests.append(_test("external_manifest_present", False, True, False,
                           "sibling release_manifest.json"))
        tests.append(_test("manifest_required_not_skipped", False, True, False,
                           "missing manifest is FAIL, not a skipped test"))
        return tests
    man = _read_json(Path(manifest_path))
    tests.append(_test("manifest_run_id", man.get("run_id") == run.name, run.name, man.get("run_id"),
                       str(manifest_path)))
    tests.append(_test("manifest_code_version", man.get("code_version") == CODE_VERSION, CODE_VERSION,
                       man.get("code_version"), str(manifest_path)))
    parts = man.get("parts") or []
    tests.append(_test("manifest_zip_parts", len(parts) >= 3, ">=3", len(parts), str(manifest_path)))
    max_bytes = 2 * 1024 * 1024 * 1024
    tests.append(_test("manifest_each_zip_le_2GiB",
                       all(int(p.get("bytes", max_bytes + 1)) <= max_bytes for p in parts),
                       f"<={max_bytes}",
                       [int(p.get("bytes", -1)) for p in parts],
                       str(manifest_path)))
    for part in parts:
        zp = Path(manifest_path).parent / part["file"]
        if not zp.exists():
            tests.append(_test(f"zip_exists_{part['file']}", False, True, False, str(zp)))
            continue
        size = zp.stat().st_size
        tests.append(_test(f"zip_bytes_{part['file']}", size == int(part["bytes"]), part["bytes"], size,
                           str(zp)))
        h = hashlib.sha256()
        with zp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        sha = h.hexdigest()
        tests.append(_test(f"zip_sha256_{part['file']}", sha == part["sha256"], part["sha256"], sha,
                           str(zp)))
        try:
            with zipfile.ZipFile(zp) as zf:
                bad = zf.testzip()
                tests.append(_test(f"zip_crc_{part['file']}", bad is None, None, bad, str(zp)))
                tests.append(_test(f"zip_members_{part['file']}", len(zf.infolist()) == int(part["n_members"]),
                                   part["n_members"], len(zf.infolist()), str(zp)))
                names = [i.filename.replace("\\", "/") for i in zf.infolist()]
                dup = sorted({n for n in names if names.count(n) > 1})
                unsafe = [n for n in names if n.startswith("/") or n.startswith("\\") or ".." in n.split("/")]
                tests.append(_test(f"zip_no_dup_paths_{part['file']}", len(dup) == 0, 0, dup[:8], str(zp)))
                tests.append(_test(f"zip_no_unsafe_paths_{part['file']}", len(unsafe) == 0, 0, unsafe[:8], str(zp)))
        except (zipfile.BadZipFile, OSError) as exc:
            tests.append(_test(f"zip_crc_{part['file']}", False, "valid zip", str(exc), str(zp)))
    inner = run / "11_reproducibility" / "package_parts.json"
    if inner.exists():
        inn = _read_json(inner)
        has_sha = False
        for p in inn.get("parts") or []:
            if "sha256" in p:
                has_sha = True
        tests.append(_test("inner_package_parts_no_sha", (not has_sha) or inn.get("role") == "part_list_without_own_sha",
                           "no self SHA or marked part list", inn.get("role"), str(inner)))
    return tests


def check_stat_tables(run: Path) -> list[dict]:
    tests = []
    fr = run / "06_statistics" / "factorial_effects_frozen.csv"
    if fr.exists():
        fx = pd.read_csv(fr)
        tests.append(_test("factorial_frozen_50_rows", len(fx) == 50, 50, len(fx),
                           "factorial_effects_frozen.csv"))
        if {"lo", "hi"} <= set(fx.columns):
            tests.append(_test("factorial_frozen_has_ci", fx["lo"].notna().any(), True,
                               int(fx["lo"].notna().sum()), "factorial_effects_frozen.csv"))
    else:
        tests.append(_test("factorial_frozen_50_rows", False, 50, "missing",
                           "06_statistics/factorial_effects_frozen.csv"))
    early = run / "06_statistics" / "switch_early_contrasts.csv"
    if early.exists():
        c = pd.read_csv(early)
        tests.append(_test("early_contrasts_present", len(c) > 0, ">0", len(c),
                           "switch_early_contrasts.csv"))
        if "diff_mean" in c.columns:
            tests.append(_test("early_contrasts_have_diff", c["diff_mean"].notna().any(), True,
                               int(c["diff_mean"].notna().sum()), "switch_early_contrasts.csv"))
    gate = run / "04_numerics" / "claim_gate.json"
    if gate.exists():
        g = _read_json(gate)
        tests.append(_test("claim_gate_present", "claim_allowed" in g, True, list(g.keys())[:6],
                           "claim_gate.json"))
        tests.append(_test("current_only_not_confirmed",
                           g.get("current_only_numerically_confirmed") is False
                           or g.get("claim_allowed") is False,
                           False, g.get("claim_allowed"), "claim_gate.json"))
    st = run / "04_numerics" / "dt_f02_status.csv"
    tests.append(_test("dt_f02_status_present", st.exists(), True, st.exists(),
                       "04_numerics/dt_f02_status.csv"))
    return tests


def check_imports(run: Path) -> list[dict]:
    tests = []
    phase = run / "02_code" / "experiment" / "article1_g" / "phase.py"
    tests.append(_test("phase_module_shipped", phase.exists(), True, phase.exists(),
                       "02_code/experiment/article1_g/phase.py"))
    try:
        from experiment.article1_g.phase import score_with_1to1  # noqa: F401
        tests.append(_test("import_article1_g_phase", True, "importable", "ok",
                           "experiment.article1_g.phase"))
    except Exception as exc:
        tests.append(_test("import_article1_g_phase", False, "importable",
                           f"{type(exc).__name__}: {exc}", "experiment.article1_g.phase"))
    try:
        from experiment.article1_g_final.classify import atlas_type  # noqa: F401
        tests.append(_test("import_frozen_classifier", True, "importable", "ok",
                           "experiment.article1_g_final.classify.atlas_type"))
    except Exception as exc:
        tests.append(_test("import_frozen_classifier", False, "importable",
                           f"{type(exc).__name__}: {exc}", "experiment.article1_g_final.classify"))
    return tests


def check_reconciliation(run: Path) -> list[dict]:
    tests = []
    rp = run / "06_statistics" / "class_reconciliation.csv"
    mp_p = run / "05_processed" / "map_runs.csv"
    cp = run / "05_processed" / "map_cells.csv"
    if not rp.exists():
        return [_test("class_reconciliation_present", False, True, False,
                      "06_statistics/class_reconciliation.csv")]
    recon = pd.read_csv(rp, keep_default_na=False, low_memory=False)
    tests.append(_test("class_reconciliation_present", True, True, True, str(rp)))
    tests.append(_test("class_reconciliation_7520", len(recon) == 7520, 7520, len(recon), str(rp)))
    need = {"run_id", "old_label", "rescore_label", "final_label", "discrepancy_reason"}
    path_col = "npz_path" if "npz_path" in recon.columns else ("trace" if "trace" in recon.columns else None)
    tests.append(_test("class_reconciliation_columns", need <= set(recon.columns) and path_col is not None,
                       sorted(need | {"npz_path"}), sorted(recon.columns)[:12], str(rp)))
    unresolved = recon[recon.decision.astype(str).str.upper() == "UNRESOLVED"] if "decision" in recon.columns else recon.iloc[0:0]
    empty_final = recon[recon.final_label.astype(str).isin(["", "nan", "None", "NA"])]
    tests.append(_test("class_reconciliation_unresolved_0",
                       len(unresolved) == 0 and len(empty_final) == 0, 0,
                       int(len(unresolved) + len(empty_final)), str(rp)))
    if mp_p.exists():
        mp = pd.read_csv(mp_p, low_memory=False)
        tests.append(_test("map_runs_has_window_dfreq_hz", "window_dfreq_hz" in mp.columns,
                           True, "window_dfreq_hz" in mp.columns, "map_runs.csv"))
        if "window_dfreq_hz" in mp.columns:
            w = pd.to_numeric(mp["window_dfreq_hz"], errors="coerce")
            inactive = mp["atlas_type"].astype(str).eq("inactive") if "atlas_type" in mp.columns else False
            n_cyc = pd.to_numeric(mp["n_cycles"], errors="coerce") if "n_cycles" in mp.columns else 1
            allowed_na = inactive | (n_cyc.fillna(0) == 0)
            n_bad = int((w.isna() & (~allowed_na)).sum())
            tests.append(_test("map_runs_window_dfreq_filled", n_bad == 0, 0, n_bad,
                               "NaN window_dfreq_hz allowed only for inactive/rest (n_cycles=0)"))
        if {"run_id", "atlas_type"} <= set(mp.columns) and {"run_id", "final_label"} <= set(recon.columns):
            m = mp[["run_id", "atlas_type"]].merge(recon[["run_id", "final_label"]], on="run_id", how="left")
            mism = m[m.atlas_type.astype(str) != m.final_label.astype(str)]
            tests.append(_test("map_runs_match_final_labels", mism.empty, 0, int(len(mism)),
                               "map_runs.csv ⨝ class_reconciliation.csv",
                               keys=mism.head(8).to_dict("records") if len(mism) else []))
    if cp.exists():
        cells = pd.read_csv(cp)
        tests.append(_test("map_cells_232_after_reconcile", len(cells) == 232, 232, len(cells),
                           "map_cells.csv"))
        watch = ((20.0, 150.0), (20.0, 180.0), (140.0, 20.0), (150.0, 20.0), (20.0, 170.0), (39.0, 39.0))
        wp = run / "06_statistics" / "watched_cells.json"
        tests.append(_test("watched_cells_documented", wp.exists(), True, wp.exists(),
                           "06_statistics/watched_cells.json"))
        if wp.exists():
            documented = {(float(c["i_flex"]), float(c["i_ext"])) for c in _read_json(wp).get("cells") or []}
            missing = [w for w in watch if w not in documented]
            tests.append(_test("watched_cells_six", len(missing) == 0, 0, missing,
                               "watched_cells.json"))
    return tests


def check_rebuild_diff(run: Path) -> list[dict]:
    p = run / "12_qa" / "rebuild_diff.csv"
    if not p.exists():
        return [_test("rebuild_diff_present", False, True, False, "12_qa/rebuild_diff.csv")]
    d = pd.read_csv(p, keep_default_na=False)
    if "status" not in d.columns:
        return [_test("rebuild_diff_status_col", False, "status", list(d.columns), str(p))]
    fails = d[d.status.astype(str).str.upper() == "FAIL"]
    tests = [_test("rebuild_within_tolerance", fails.empty, 0, int(len(fails)),
                   "rebuild_diff.csv", keys=fails.head(12).to_dict("records") if len(fails) else [])]
    tests.append(_test("rebuild_diff_row_level", len(d) >= 500, ">=500 compared values",
                       len(d), "rebuild_diff.csv must list every compared value, not a 18-row summary"))
    tol_p = run / "12_qa" / "rebuild_tol.json"
    tests.append(_test("rebuild_tol_frozen", tol_p.exists(), True, tol_p.exists(),
                       "12_qa/rebuild_tol.json written before rebuild"))
    atlas = d[d.metric.astype(str) == "atlas_type"] if "metric" in d.columns else d.iloc[0:0]
    atlas_na = atlas[atlas.status.astype(str).str.upper().isin(["NA", "N/A", "NAN"])]
    masked = atlas_na[~atlas_na.note.astype(str).str.contains("both_undefined|missing_npz", case=False, na=False)] if "note" in atlas_na.columns else atlas_na
    tests.append(_test("rebuild_atlas_not_NA_masked", masked.empty, 0, int(len(masked)),
                       "atlas_type class errors must be FAIL, not NA",
                       keys=masked.head(8).to_dict("records") if len(masked) else []))
    cells_m = d[d.metric.astype(str) == "mode_type"] if "metric" in d.columns else d.iloc[0:0]
    cell_fail = cells_m[cells_m.status.astype(str).str.upper() == "FAIL"]
    tests.append(_test("rebuild_cell_mode_0_fail", cell_fail.empty, 0, int(len(cell_fail)),
                       "rebuild_diff.csv mode_type",
                       keys=cell_fail.head(8).to_dict("records") if len(cell_fail) else []))
    return tests


def check_figures_exported(run: Path) -> list[dict]:
    tests = []
    for stem, folder, widths in (
        ("figF01_map", "08_figures_main", [180]),
        ("figF02_diag", "08_figures_main", [85]),
        ("figF04_early", "08_figures_main", [180]),
        ("figF05_cycles", "08_figures_main", [180]),
        ("figS01_dt", "09_figures_supplement", [180]),
    ):
        for ext in ("pdf", "svg", "png"):
            p = run / folder / ext / f"{stem}.{ext}"
            tests.append(_test(f"export_{stem}_{ext}", p.exists() and p.stat().st_size > 1000,
                               True, p.exists(), str(p)))
        for w in widths:
            jp = run / folder / "journal_widths" / f"{stem}_{w}mm.png"
            tests.append(_test(f"journal_{stem}_{w}mm", jp.exists() and jp.stat().st_size > 1000,
                               True, jp.exists(), str(jp)))
    vis = run / "12_qa" / "visual_check_sheet.png"
    tests.append(_test("visual_check_sheet", vis.exists(), True, vis.exists(), str(vis)))
    return tests


def check_basics(run: Path) -> list[dict]:
    tests = []
    synth = _read_json(run / "03_tests" / "synthetic_tests.json")
    tests.append(_test("synth_all_pass", bool(synth.get("all_pass")), True, synth.get("all_pass"),
                       "03_tests/synthetic_tests.json", keys=synth.get("failed") or []))
    cells_p = run / "05_processed" / "map_cells.csv"
    mp_p = run / "05_processed" / "map_runs.csv"
    cells = pd.read_csv(cells_p) if cells_p.exists() else pd.DataFrame()
    mp = pd.read_csv(mp_p) if mp_p.exists() else pd.DataFrame()
    tests.append(_test("n_cells_232", len(cells) == 232, 232, len(cells), "map_cells.csv"))
    tests.append(_test("n_runs_7520", len(mp) == 7520, 7520, len(mp), "map_runs.csv"))
    if len(cells):
        tests.append(_test("runs_sum_match", int(cells.n_runs.sum()) == len(mp), len(mp),
                           int(cells.n_runs.sum()), "map_cells n_runs sum"))
        qa = _read_json(run / "06_statistics" / "map_qa.json")
        n_inact = int((cells.mode_type == "inactive").sum())
        n_uni = int((cells.mode_type == "unilateral").sum())
        tests.append(_test("modal_inactive_matches_qa",
                           n_inact == int(qa.get("n_modal_inactive", n_inact)),
                           qa.get("n_modal_inactive"), n_inact, "map_cells vs map_qa.json"))
        tests.append(_test("modal_unilateral_matches_qa",
                           n_uni == int(qa.get("n_modal_unilateral", n_uni)),
                           qa.get("n_modal_unilateral"), n_uni, "map_cells vs map_qa.json"))
        tests.append(_test("modal_inactive_only_00",
                           n_inact == 1 and len(cells[(cells.mode_type == "inactive")
                                                      & np.isclose(cells.i_flex, 0)
                                                      & np.isclose(cells.i_ext, 0)]) == 1,
                           1, n_inact, "map_cells"))
    chp = run / "04_numerics" / "dt_choice.csv"
    if chp.exists():
        ch = pd.read_csv(chp)
        sub = ch[np.isclose(ch.i_flex, ch.i_ext) & (ch.i_flex >= 37.5) & (ch.i_flex <= 41.5)
                 & (ch.noise_mode.astype(str) == "relative")]
        bad = sub[sub.overall.isin(["pass", "pass_rest"])]
        tests.append(_test("pts_38_41_not_confirmed", len(bad) == 0, 0, len(bad), "dt_choice.csv"))
    return tests


def run_all_tests(run: Path, manifest_path: Path | None = None, require_rebuild: bool = True,
                  require_manifest: bool = True) -> dict:
    tests = []
    tests += check_imports(run)
    tests += check_reconciliation(run)
    tests += check_basics(run)
    tests += check_f05(run)
    tests += check_f02(run)
    tests += check_holm(run)
    tests += check_stat_tables(run)
    tests += check_text_claims(run)
    tests += check_paths_and_npz(run)
    tests += check_figures_exported(run)
    if require_manifest:
        tests += check_manifest(run, manifest_path)
    if require_rebuild:
        tests += check_rebuild_diff(run)
    fails = [t for t in tests if t["status"] == "FAIL"]
    status = "READY_FOR_MANUSCRIPT" if not fails else "NOT_READY"
    if require_rebuild:
        rd = run / "12_qa" / "rebuild_diff.csv"
        if not rd.exists() or any(t["test"] == "rebuild_within_tolerance" and t["status"] == "FAIL" for t in tests):
            status = "NOT_READY"
    return {"status": status, "n_tests": len(tests), "n_fail": len(fails), "tests": tests,
            "code_version": CODE_VERSION}
