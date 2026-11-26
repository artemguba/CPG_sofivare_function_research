"""Acceptance tests. READY only if every required check PASSes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.paths import is_absolute_active_path, rel_trace
from experiment.article1_g_uniform.common import CODE_VERSION, N_LOCAL, N_SURVEY, PT_2020, g5_nodes, local_nodes
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import write_json


def _t(name, ok, expected, actual, source):
    return {"test": name, "status": "PASS" if bool(ok) else "FAIL",
            "expected": expected, "actual": actual, "source": source}


def main() -> dict:
    run = current_run()
    tests = []
    cells_p = run / "05_processed" / "grid5_cells.csv"
    per_p = run / "05_processed" / "per_run_metrics.csv"
    loc_p = run / "05_processed" / "local_cells.csv"
    design_p = run / "04_numerics" / "grid_design.csv"
    lock_p = run / "01_frozen_plan" / "protocol_lock.json"
    man_p = run / "05_processed" / "runs_manifest.csv"
    tests.append(_t("protocol_lock", lock_p.exists(), True, lock_p.exists(), str(lock_p)))
    tests.append(_t("grid_design", design_p.exists(), True, design_p.exists(), str(design_p)))
    if not cells_p.exists() or not per_p.exists():
        tests.append(_t("tables_present", False, True, False, "grid5_cells/per_run_metrics"))
        report = {"status": "NOT_READY", "n_fail": sum(t["status"] == "FAIL" for t in tests),
                  "n_tests": len(tests), "tests": tests, "code_version": CODE_VERSION}
        write_json(run / "12_qa" / "verification_report.json", report)
        return report
    cells = pd.read_csv(cells_p)
    per = pd.read_csv(per_p, low_memory=False)
    tests.append(_t("g5_1681", len(cells) == 1681, 1681, len(cells), "grid5_cells.csv"))
    tests.append(_t("g5_n20", int((cells.n_runs >= N_SURVEY).sum()) == 1681, 1681,
                    int((cells.n_runs >= N_SURVEY).sum()), "grid5_cells n_runs"))
    missing = []
    for a, b in g5_nodes():
        h = cells[np.isclose(cells.i_flex, a) & np.isclose(cells.i_ext, b)]
        if h.empty or int(h.iloc[0].n_runs) < N_SURVEY:
            missing.append((a, b))
    tests.append(_t("g5_no_missing_nodes", len(missing) == 0, 0, missing[:12], "G5 nodes"))
    if loc_p.exists():
        loc = pd.read_csv(loc_p)
        tests.append(_t("L_81", len(loc) == 81, 81, len(loc), "local_cells.csv"))
        tests.append(_t("L_n100", int((loc.n_runs >= N_LOCAL).sum()) == 81, 81,
                        int((loc.n_runs >= N_LOCAL).sum()), "local n_runs"))
    else:
        tests.append(_t("L_81", False, 81, 0, "local_cells.csv missing"))
        loc = pd.DataFrame()
    h20 = per[np.isclose(per.i_flex, PT_2020[0]) & np.isclose(per.i_ext, PT_2020[1])]
    tests.append(_t("pt_20_20_n100", int(h20.noise_seed.nunique()) >= N_LOCAL, N_LOCAL,
                    int(h20.noise_seed.nunique()) if len(h20) else 0, "per_run (20,20)"))
    if "atlas_type" in per.columns and "n_runs" in cells.columns:
        kcols = [c for c in cells.columns if c.startswith("k_")]
        bad_sum = 0
        if kcols:
            ks = cells[kcols].sum(axis=1)
            bad_sum = int((ks.round() != cells.n_runs.round()).sum())
        tests.append(_t("class_counts_sum_n", bad_sum == 0, 0, bad_sum, "grid5_cells k_* vs n_runs"))
        if len(loc) and kcols:
            lk = [c for c in loc.columns if c.startswith("k_")]
            if lk:
                bad_l = int((loc[lk].sum(axis=1).round() != loc.n_runs.round()).sum())
                tests.append(_t("local_class_counts_sum_n", bad_l == 0, 0, bad_l, "local_cells k_* vs n_runs"))
    if "phase_error_peaks_deg" in per.columns:
        irr = per[per.atlas_type.astype(str).isin(["inactive", "unilateral", "irregular"])]
        z = irr[pd.to_numeric(irr.phase_error_peaks_deg, errors="coerce").fillna(1).eq(0)]
        tests.append(_t("phase_na_not_zero", z.empty, 0, int(len(z)), "undefined phase not 0"))
    dups = per.duplicated(subset=["i_flex", "i_ext", "noise_seed", "dt_ms"]).sum()
    tests.append(_t("no_duplicate_realizations", int(dups) == 0, 0, int(dups), "per_run_metrics"))
    modes = per.get("noise_mode", pd.Series(dtype=str)).astype(str).unique().tolist()
    tests.append(_t("noise_relative_only_prod",
                    all(m in ("relative", "nan") or m == "relative" for m in modes if str(m) != "nan"),
                    ["relative"], modes, "per_run noise_mode"))
    abs_paths = 0
    if "trace" in per.columns:
        for v in per.trace.astype(str).head(5000):
            if is_absolute_active_path(rel_trace(v)):
                abs_paths += 1
    tests.append(_t("relative_trace_paths", abs_paths == 0, 0, abs_paths, "per_run trace"))
    dt_p = run / "05_processed" / "dt_validation.csv"
    if dt_p.exists():
        dt = pd.read_csv(dt_p)
        wp = cells[cells.get("working_point", 0) == 1] if "working_point" in cells.columns else cells.iloc[0:0]
        if len(loc) and "working_point" in loc.columns:
            wp_l = loc[loc.working_point == 1]
            wp = pd.concat([wp, wp_l], ignore_index=True) if len(wp) else wp_l
        bad_wp = []
        for _, r in wp.iterrows():
            h = dt[np.isclose(dt.i_flex, r.i_flex) & np.isclose(dt.i_ext, r.i_ext)]
            if h.empty or str(h.iloc[0].overall) != "dt_pass":
                bad_wp.append((float(r.i_flex), float(r.i_ext)))
        tests.append(_t("working_all_dt_pass", len(bad_wp) == 0, 0, bad_wp[:12], "working_point vs dt_validation"))
        n_unr = int((dt.overall.astype(str) == "dt_unresolved").sum())
        tests.append(_t("dt_unresolved_listed", True, True, n_unr, "dt_validation.csv"))
    else:
        tests.append(_t("dt_validation_present", False, True, False, "dt_validation.csv"))
    reb_p = run / "12_qa" / "rebuild_report.json"
    if reb_p.exists():
        reb = json.loads(reb_p.read_text(encoding="utf-8"))
        tests.append(_t("rebuild_from_npz", reb.get("status") == "PASS", "PASS", reb.get("status"),
                        "rebuild_report.json"))
    fig_src = run / "07_figure_source_data"
    tests.append(_t("figure_source_data", fig_src.exists() and any(fig_src.glob("*.csv")),
                    True, fig_src.exists(), "07_figure_source_data"))
    if man_p.exists():
        man = pd.read_csv(man_p)
        tests.append(_t("runs_manifest_rows", len(man) == len(per), len(per), len(man), "runs_manifest.csv"))
        empty_sha = int((man.sha256.astype(str).str.len() < 64).sum()) if "sha256" in man.columns else len(man)
        tests.append(_t("runs_manifest_sha256", empty_sha == 0, 0, empty_sha, "runs_manifest sha256"))
    else:
        tests.append(_t("runs_manifest", False, True, False, "runs_manifest.csv"))
    extra_rule = run / "04_numerics" / "extra100_rule_frozen.json"
    tests.append(_t("extra100_rule_frozen", extra_rule.exists(), True, extra_rule.exists(),
                    "extra100_rule_frozen.json"))
    fails = [t for t in tests if t["status"] == "FAIL"]
    status = "READY_FOR_MANUSCRIPT" if not fails else "NOT_READY"
    report = {"status": status, "n_tests": len(tests), "n_fail": len(fails),
              "failed": [t["test"] for t in fails], "tests": tests, "code_version": CODE_VERSION}
    write_json(run / "12_qa" / "verification_report.json", report)
    lines = [f"# Verification {status}", "", f"tests={len(tests)} fail={len(fails)}", ""]
    if fails:
        lines.append("## Failed checks")
        for t in fails:
            lines.append(f"- `{t['test']}` expected={t['expected']} actual={t['actual']} source={t['source']}")
        lines.append("")
    for t in tests:
        lines.append(f"- **{t['status']}** `{t['test']}` expected={t['expected']} actual={t['actual']}")
    (run / "12_qa" / "verification_report.md").write_text("\n".join(lines), encoding="utf-8")
    (run / "verification_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(status, "fail", len(fails), flush=True)
    return report


if __name__ == "__main__":
    import sys
    r = main()
    sys.exit(0 if r.get("status") == "READY_FOR_MANUSCRIPT" and r.get("n_fail") == 0 else 1)
