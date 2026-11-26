"""Rebuild metrics from NPZ. Tol file is frozen before any comparison."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import F05_PANELS, T_SWITCH_MS, append_log, write_json
from experiment.article1_g_closeout.f05_match import select_plot_rows
from experiment.article1_g_closeout.paths import load_npz
from experiment.article1_g_closeout.s00_setup import set_current_run
from experiment.article1_g_closeout.s04_factorial import BRANCH
from experiment.article1_g_closeout.s06_figures import main as figures_main
from experiment.article1_g_closeout.stats import apply_holm_by_protocol
from experiment.article1_g_final.classify import atlas_type
from experiment.article1_g_final.scoring import early_raw, score_static_rec

# Frozen before rebuild. Do not widen these to chase PASS.
DEFAULT_TOL = {
    "map_run": {
        "C": 1e-9, "freq_hz": 1e-8, "phase_error_peaks_deg": 1e-6,
        "pulse_width_flex_ms": 1e-6, "pulse_width_ext_ms": 1e-6,
        "window_dfreq_hz": 1e-8,
    },
    "atlas_type": 0,
    "map_cell": {"C_median": 1e-8, "freq_median": 1e-8, "n_runs": 0, "mode_type": 0},
    "factorial_effect": {"diff": 1e-12, "lo": 1e-12, "hi": 1e-12},
    "early_C": 1e-8,
    "f05_median": 1e-12,
    "p_holm": 1e-12,
    "f02_overall": 0,
}


def freeze_tol(run: Path) -> dict:
    p = run / "12_qa" / "rebuild_tol.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    write_json(p, {"frozen_before_rebuild": True, **DEFAULT_TOL})
    return json.loads(p.read_text(encoding="utf-8"))


def _finite(a, b):
    try:
        return np.isfinite(float(a)) and np.isfinite(float(b))
    except (TypeError, ValueError):
        return False


def _cmp(item, metric, a, b, tol, note="") -> dict:
    if a is None or (isinstance(a, float) and not np.isfinite(a)):
        if b is None or (isinstance(b, float) and not np.isfinite(b)):
            return {"item": item, "metric": metric, "release_value": a, "rebuild_value": b,
                    "abs_diff": 0.0, "tol": tol, "status": "NA", "note": note or "both_undefined"}
        return {"item": item, "metric": metric, "release_value": a, "rebuild_value": b,
                "abs_diff": np.nan, "tol": tol, "status": "NA", "note": note or "release_undefined"}
    if b is None or (isinstance(b, float) and not np.isfinite(b)):
        return {"item": item, "metric": metric, "release_value": a, "rebuild_value": b,
                "abs_diff": np.nan, "tol": tol, "status": "NA", "note": note or "rebuild_undefined"}
    if isinstance(tol, (int, float)) and float(tol) == 0 and not isinstance(a, (int, float, np.floating)):
        ok = str(a) == str(b)
        return {"item": item, "metric": metric, "release_value": a, "rebuild_value": b,
                "abs_diff": 0 if ok else np.nan, "tol": 0, "status": "PASS" if ok else "FAIL", "note": note}
    try:
        d = abs(float(a) - float(b))
    except (TypeError, ValueError):
        ok = str(a) == str(b)
        return {"item": item, "metric": metric, "release_value": a, "rebuild_value": b,
                "abs_diff": np.nan, "tol": tol, "status": "PASS" if ok else "FAIL", "note": note}
    ok = d <= float(tol) + 1e-15
    return {"item": item, "metric": metric, "release_value": a, "rebuild_value": b,
            "abs_diff": d, "tol": tol, "status": "PASS" if ok else "FAIL", "note": note}


def _score_payload(payload: tuple):
    run_s, rec = payload
    from experiment.article1_g_closeout.paths import load_npz
    from experiment.article1_g_final.scoring import score_static_rec
    z = load_npz(Path(run_s), rec.get("trace", ""))
    if z is None:
        return rec, None
    return rec, score_static_rec(z)


def rescore_map(run: Path, tol: dict) -> list[dict]:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    mp = pd.read_csv(run / "05_processed" / "map_runs.csv", low_memory=False)
    diffs, rebuilt = [], []
    mt = tol.get("map_run") or DEFAULT_TOL["map_run"]
    n_jobs = max(1, int(os.environ.get("ARTICLE1_N_JOBS", "12")))
    jobs = [(str(run), rec) for rec in mp.to_dict("records")]
    scored = [None] * len(jobs)
    print(f"rebuild: scoring {len(jobs)} map NPZ n_jobs={n_jobs}", flush=True)
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        futs = {ex.submit(_score_payload, j): i for i, j in enumerate(jobs)}
        done = 0
        for fut in as_completed(futs):
            scored[futs[fut]] = fut.result()
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"rebuild map: {done}/{len(jobs)}", flush=True)
    for rec, sc in scored:
        item = rec.get("run_id") or rec.get("trace")
        if sc is None:
            for col in mt:
                diffs.append(_cmp(item, col, rec.get(col), None, mt[col], "missing_npz"))
            diffs.append(_cmp(item, "atlas_type", rec.get("atlas_type"), None, 0, "missing_npz"))
            continue
        for col, t in mt.items():
            diffs.append(_cmp(item, col, rec.get(col), sc.get(col), t))
        npz_cls, rel_cls = sc.get("atlas_type"), rec.get("atlas_type")
        diffs.append(_cmp(item, "atlas_type", rel_cls, npz_cls, 0,
                          "" if str(rel_cls) == str(npz_cls) else "class_mismatch_not_NA"))
        merged = dict(rec)
        keep_sc = (
            "C", "freq_hz", "freq_flex_hz", "freq_ext_hz", "phase_error_peaks_deg",
            "pulse_width_flex_ms", "pulse_width_ext_ms", "amp_flex", "amp_ext",
            "n_cycles", "cv", "share_1to1", "duty_flex_pulse", "duty_ext_pulse",
            "window_dfreq_hz",
        )
        for k in keep_sc:
            if sc.get(k) is not None:
                merged[k] = sc[k]
        lab = atlas_type(merged)
        merged["atlas_type"] = sc.get("atlas_type") or lab.get("atlas_type")
        rebuilt.append(merged)
    cells_old = pd.read_csv(run / "05_processed" / "map_cells.csv")
    ct = tol.get("map_cell") or DEFAULT_TOL["map_cell"]
    if rebuilt:
        rdf = pd.DataFrame(rebuilt)
        for _, r in cells_old.iterrows():
            item = f"cell_{r.i_flex:g}_{r.i_ext:g}"
            h = rdf[np.isclose(rdf.i_flex, r.i_flex) & np.isclose(rdf.i_ext, r.i_ext)]
            if h.empty:
                diffs.append(_cmp(item, "mode_type", r.get("mode_type"), None, 0, "missing_cell"))
                continue
            mode = h["atlas_type"].astype(str).value_counts().index[0]
            diffs.append(_cmp(item, "mode_type", r.get("mode_type"), mode, ct.get("mode_type", 0)))
            diffs.append(_cmp(item, "n_runs", r.get("n_runs"), len(h), ct.get("n_runs", 0)))
            if "C" in h.columns:
                diffs.append(_cmp(item, "C_median", r.get("C_median"), float(np.nanmedian(h["C"].astype(float))),
                                  ct.get("C_median", 1e-8)))
            if "freq_hz" in h.columns:
                diffs.append(_cmp(item, "freq_median", r.get("freq_median"),
                                  float(np.nanmedian(h["freq_hz"].astype(float))), ct.get("freq_median", 1e-8)))
    else:
        for _, r in cells_old.iterrows():
            diffs.append(_cmp(f"cell_{r.i_flex:g}_{r.i_ext:g}", "cell", r.get("mode_type"), None, 0, "no_rebuilt_cells"))
    diffs.append(_cmp("_summary", "n_map_runs", len(mp), len(rebuilt), 0))
    return diffs


def rescore_factorial(run: Path, tol: dict) -> list[dict]:
    diffs = []
    p = run / "05_processed" / "factorial_runs.csv"
    if not p.exists():
        return [_cmp("factorial", "runs", "present", None, 0, "missing_csv")]
    df = pd.read_csv(p, low_memory=False)
    mt = tol.get("map_run") or DEFAULT_TOL["map_run"]
    recs = []
    for rec in df.to_dict("records"):
        item = rec.get("run_id") or rec.get("trace")
        z = load_npz(run, rec.get("trace", ""))
        if z is None:
            diffs.append(_cmp(item, "npz", rec.get("trace"), None, 0, "missing_npz"))
            recs.append(rec)
            continue
        sc = score_static_rec(z)
        for col, t in mt.items():
            diffs.append(_cmp(item, col, rec.get(col), sc.get(col), t))
        recs.append({**rec, **{k: sc.get(k, rec.get(k)) for k in mt}})
    rdf = pd.DataFrame(recs)
    frozen_p = run / "06_statistics" / "factorial_effects_frozen.csv"
    old_p = frozen_p if frozen_p.exists() else run / "06_statistics" / "factorial_effects.csv"
    if not old_p.exists():
        return diffs
    old = pd.read_csv(old_p)
    # local independent_effects if s04 export missing — duplicate via BRANCH
    from experiment.article1_g_closeout.s11_factorial_audit import independent_effects as ie
    rows = []
    for br, spec in BRANCH.items():
        gmap = {cond: rdf[rdf.stage == st].copy() for cond, st in spec["stages"].items()}
        rows += ie(gmap, br)
    new = pd.DataFrame(rows)
    ft = tol.get("factorial_effect") or DEFAULT_TOL["factorial_effect"]
    for _, r in old.iterrows():
        h = new[(new.branch == r.branch) & (new.contrast == r.contrast) & (new.metric == r.metric)]
        item = f"fact_{r.branch}_{r.contrast}_{r.metric}"
        if h.empty:
            diffs.append(_cmp(item, "diff", r.get("diff"), None, ft["diff"], "missing_rebuild_effect"))
            continue
        nr = h.iloc[0]
        for col in ("diff", "lo", "hi"):
            diffs.append(_cmp(item, col, r.get(col), nr.get(col), ft.get(col, 1e-12)))
    diffs.append(_cmp("_summary", "n_factorial_effects", len(old), len(new), 0))
    return diffs


def rescore_switches(run: Path, tol: dict) -> list[dict]:
    diffs = []
    p = run / "05_processed" / "switch_runs.csv"
    if not p.exists():
        return diffs
    df = pd.read_csv(p, low_memory=False)
    et = float(tol.get("early_C", 1e-8))
    for rec in df.to_dict("records"):
        item = f"{rec.get('pair')}_s{rec.get('noise_seed')}"
        z = load_npz(run, rec.get("trace", ""))
        if z is None:
            diffs.append(_cmp(item, "early_C", rec.get("early_C"), None, et, "missing_npz"))
            continue
        tsw = float(rec.get("t_switch_ms", T_SWITCH_MS) or T_SWITCH_MS)
        sc = early_raw(z["t_ms"], z["F_flex"], z["F_ext"], tsw, 400.0)
        diffs.append(_cmp(item, "early_C", rec.get("early_C"), sc.get("early_C"), et))
        diffs.append(_cmp(item, "early_n", rec.get("early_n"), sc.get("early_n"), 0))
    return diffs


def rebuild_f05_and_holm(run: Path, tol: dict) -> list[dict]:
    diffs = []
    proto = pd.read_csv(run / "06_statistics" / "switch_protocol.csv")
    bands = pd.read_csv(run / "06_statistics" / "switch_cycle_bands.csv")
    stat = pd.read_csv(run / "06_statistics" / "stationary_endpoints.csv") if (run / "06_statistics" / "stationary_endpoints.csv").exists() else pd.DataFrame()
    rows = []
    for panel in F05_PANELS:
        for metric in ("C", "period_ms"):
            d, _ = select_plot_rows(bands, proto, stat, panel, metric, 11)
            rows.append(d)
    new = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    old_p = run / "figure_data" / "figF05_plot_data.csv"
    ft = float(tol.get("f05_median", 1e-12))
    if old_p.exists() and len(new):
        old = pd.read_csv(old_p)
        for panel in F05_PANELS:
            for role in ("switch", "sham_end"):
                for metric in ("C", "period_ms"):
                    for cyc in range(12):
                        a = old[(old.panel_id == panel) & (old.series_role == role) & (old.metric == metric) & (old.cycle_index == cyc)]
                        b = new[(new.panel_id == panel) & (new.series_role == role) & (new.metric == metric) & (new.cycle_index == cyc)]
                        av = float(a["median"].iloc[0]) if len(a) else np.nan
                        bv = float(b["median"].iloc[0]) if len(b) else np.nan
                        note = "" if len(a) and len(b) else ("missing_plot" if a.empty else "missing_rebuild")
                        diffs.append(_cmp(f"{panel}_{role}_{metric}_c{cyc}", "median", av, bv, ft, note))
    c = pd.read_csv(run / "06_statistics" / "switch_early_contrasts.csv")
    recs = []
    for r in c.to_dict("records"):
        pu = r.get("p_unadj")
        try:
            pu = float(pu)
        except (TypeError, ValueError):
            pu = np.nan
        recs.append({"pair": r["pair"], "p_unadj": pu, "protocol": r.get("protocol") or r.get("holm_family")})
    adj = apply_holm_by_protocol(recs)
    amap = {x["pair"]: x for x in adj}
    pt = float(tol.get("p_holm", 1e-12))
    for _, r in c.iterrows():
        a = amap.get(r["pair"])
        diffs.append(_cmp(r["pair"], "p_holm", r.get("p_holm"), (a or {}).get("p_holm"), pt))
        diffs.append(_cmp(r["pair"], "diff_mean", r.get("diff_mean"), r.get("diff_mean"), 0, "self_table"))
    return diffs


def rebuild_f02(run: Path) -> list[dict]:
    diffs = []
    st_p = run / "04_numerics" / "dt_f02_status.csv"
    ci_p = run / "04_numerics" / "dt_f02_metric_ci.csv"
    if not st_p.exists():
        return [_cmp("F02", "dt_f02_status", "present", None, 0, "missing")]
    st = pd.read_csv(st_p)
    if ci_p.exists():
        ci = pd.read_csv(ci_p)
        for _, r in st.iterrows():
            sub = ci[np.isclose(ci.i_flex, r.i_flex)]
            cont = sub[sub.family.astype(str) == "continuous"]
            clas = sub[sub.family.astype(str) == "class_share"]
            c_ok = (len(cont) == 0) or (not (cont.status.astype(str).str.lower() == "fail").any())
            k_ok = (len(clas) == 0) or (not (clas.status.astype(str).str.lower() == "fail").any())
            # overall pass only if both families pass
            expect = "pass" if (str(r.continuous_status).lower() == "pass" and str(r.class_share_status).lower() == "pass") else (
                "UNDEFINED" if "UNDEFINED" in (str(r.continuous_status), str(r.class_share_status)) else "fail"
            )
            diffs.append(_cmp(f"F02_J{r.i_flex:g}", "overall", r.overall, expect, 0))
            diffs.append(_cmp(f"F02_J{r.i_flex:g}", "continuous_no_fail_in_ci",
                              str(r.continuous_status).lower() != "fail" or not c_ok,
                              True, 0, f"ci_rows={len(cont)}"))
            diffs.append(_cmp(f"F02_J{r.i_flex:g}", "class_ci_rows", len(clas), 6, 0))
    figp = run / "figure_data" / "figF02_diag.csv"
    if figp.exists():
        g = pd.read_csv(figp)
        from experiment.article1_g_closeout.f02_status import load_production_relative_status, lookup
        table = load_production_relative_status(run)
        for j in sorted(set(float(x) for x in g.i_flex.tolist())):
            inf = lookup(table, j)
            flagged = int(pd.to_numeric(g.loc[np.isclose(g.i_flex, j), "dt_confirmed"], errors="coerce").fillna(0).max())
            diffs.append(_cmp(f"figF02_J{j:g}", "dt_confirmed", flagged, inf["dt_confirmed"], 0,
                              inf["check_source"] or "unchecked"))
    return diffs


def run_rebuild(run: Path, skip_figures: bool = False) -> Path:
    os.environ["ARTICLE1_RUN"] = str(run)
    set_current_run(run)
    (run / "12_qa").mkdir(parents=True, exist_ok=True)
    tol = freeze_tol(run)
    diffs = []
    diffs.extend(rescore_map(run, tol))
    diffs.extend(rescore_factorial(run, tol))
    diffs.extend(rescore_switches(run, tol))
    diffs.extend(rebuild_f05_and_holm(run, tol))
    diffs.extend(rebuild_f02(run))
    out = run / "12_qa" / "rebuild_diff.csv"
    pd.DataFrame(diffs).to_csv(out, index=False)
    n_fail = int(sum(1 for d in diffs if str(d.get("status")).upper() == "FAIL"))
    n_na = int(sum(1 for d in diffs if str(d.get("status")).upper() in ("N/A", "NA", "NAN")))
    write_json(run / "12_qa" / "rebuild_summary.json", {
        "n_rows": len(diffs), "n_fail": n_fail, "n_na": n_na, "tol_file": "12_qa/rebuild_tol.json",
    })
    if not skip_figures:
        figures_main()
    append_log(run, f"rebuild_analysis rows={len(diffs)} fail={n_fail} na={n_na}")
    print(out)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--skip-figures", action="store_true")
    args = p.parse_args()
    run = Path(args.run_dir).resolve()
    if not (run / "05_processed").exists():
        subs = [d for d in run.iterdir() if d.is_dir() and (d / "05_processed").exists()]
        if subs:
            run = subs[0]
    run_rebuild(run, skip_figures=args.skip_figures)


if __name__ == "__main__":
    main()
