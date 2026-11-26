"""Rebuild per-run scores from named NPZ and cell summaries from per-run rows."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.paths import load_npz, rel_trace
from experiment.article1_g_closeout.stats import agg_cells
from experiment.article1_g_final.scoring import score_static_rec
from experiment.article1_g_uniform.common import DT_MS
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_g_uniform.s07_metrics import _survey20
from experiment.article1_muscle.common import append_log, write_json

TOL = {"C": 1e-9, "freq_hz": 1e-8, "phase_error_peaks_deg": 1e-6, "window_dfreq_hz": 1e-8}


def _ok_num(a, b, tol) -> bool:
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not fa and not fb:
        return True
    if fa != fb:
        return False
    return abs(float(a) - float(b)) <= tol + 1e-15


def main() -> dict:
    run = current_run()
    per = pd.read_csv(run / "05_processed" / "per_run_metrics.csv", low_memory=False)
    cells = pd.read_csv(run / "05_processed" / "grid5_cells.csv")
    from joblib import Parallel, delayed

    def _check_row(run_s, rel, i_f, i_e, seed, atlas, nums):
        from pathlib import Path
        from experiment.article1_g_closeout.paths import load_npz
        from experiment.article1_g_final.scoring import score_static_rec
        payload = load_npz(Path(run_s), rel)
        if payload is None:
            return {"kind": "missing_npz", "i_flex": i_f, "i_ext": i_e, "noise_seed": seed, "trace": rel}
        sc = score_static_rec(payload)
        if str(sc.get("atlas_type")) != str(atlas):
            return {"kind": "atlas", "i_flex": i_f, "i_ext": i_e, "noise_seed": seed,
                    "table": atlas, "rebuild": sc.get("atlas_type")}
        if str(atlas) in ("inactive", "unilateral", "irregular"):
            for col in ("phase_deg", "phase_deg_usable", "phase_error_peaks_deg", "plv", "plv_usable"):
                sc[col] = np.nan
        for col, tol in TOL.items():
            a = nums.get(col, np.nan)
            b = sc.get(col, np.nan)
            if not _ok_num(a, b, tol):
                return {"kind": col, "i_flex": i_f, "i_ext": i_e, "noise_seed": seed,
                        "table": a, "rebuild": b}
        return None

    tasks = []
    for rec in per.itertuples(index=False):
        rel = rel_trace(str(getattr(rec, "trace", "") or ""))
        nums = {col: pd.to_numeric(pd.Series([getattr(rec, col, np.nan)]), errors="coerce").iloc[0]
                for col in TOL}
        tasks.append(delayed(_check_row)(str(run), rel, rec.i_flex, rec.i_ext, rec.noise_seed,
                                         rec.atlas_type, nums))
    raw = Parallel(n_jobs=12, backend="loky")(tasks)
    fails = [x for x in raw if x is not None]
    n_npz = int(sum(1 for x in raw if not (x and x.get("kind") == "missing_npz")))
    n_checked = int(len(raw) - sum(1 for x in raw if x and x.get("kind") == "missing_npz"))
    surv = _survey20(per, run)
    rebuilt = agg_cells(surv)
    cell_fail = 0
    for _, r in cells.iterrows():
        h = rebuilt[np.isclose(rebuilt.i_flex, r.i_flex) & np.isclose(rebuilt.i_ext, r.i_ext)]
        if h.empty or int(h.iloc[0].n_runs) != int(r.n_runs):
            cell_fail += 1
            continue
        ks = [c for c in cells.columns if c.startswith("k_")]
        for c in ks:
            if c in h.columns and int(h.iloc[0][c]) != int(r[c]):
                cell_fail += 1
                break
    report = {
        "n_per_run": int(len(per)),
        "n_npz_scored": n_npz,
        "n_metric_checked": n_checked,
        "n_row_fail": len(fails),
        "n_cell_fail": cell_fail,
        "status": "PASS" if (not fails and cell_fail == 0 and n_npz == len(per)) else "FAIL",
        "fail_preview": fails[:20],
        "dt_ms_expected": DT_MS,
    }
    write_json(run / "12_qa" / "rebuild_report.json", report)
    pd.DataFrame(fails[:200]).to_csv(run / "12_qa" / "rebuild_fails.csv", index=False)
    append_log(run, f"s13: {report['status']} row_fail={len(fails)} cell_fail={cell_fail}")
    print(report["status"], len(fails), cell_fail, flush=True)
    return report


if __name__ == "__main__":
    main()
