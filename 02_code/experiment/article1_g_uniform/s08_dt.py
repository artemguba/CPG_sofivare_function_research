"""dt=0.00625 checks for working candidates, their neighbours, and the predeclared control sample."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_uniform.common import (
    DT_CONTROL_G5, DT_FINE_MS, DT_MS, N_DT_CONTROL, N_DT_WORKING, SEED_DT_NEW, STATIC_MS, TOL,
)
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_g_closeout.stats import dt_compare_split
from experiment.article1_muscle.common import append_log, write_json


def _g5_neighbors(a, b, step=5.0):
    out = []
    for da, db in ((step, 0), (-step, 0), (0, step), (0, -step)):
        x, y = a + da, b + db
        if 0 <= x <= 200 and 0 <= y <= 200:
            out.append((x, y))
    return out


def plan_jobs(run) -> pd.DataFrame:
    cells = pd.read_csv(run / "05_processed" / "grid5_cells.csv")
    locp = run / "05_processed" / "local_cells.csv"
    local = pd.read_csv(locp) if locp.exists() else pd.DataFrame()
    fullp = run / "06_statistics" / "grid_cells_full_n.csv"
    full = pd.read_csv(fullp) if fullp.exists() else pd.DataFrame()
    cand = []
    seen = set()
    for src in (local, cells, full):
        if src is None or src.empty or "lo_antiphase_peaks" not in src.columns:
            continue
        hit = src[pd.to_numeric(src.lo_antiphase_peaks, errors="coerce") >= 0.8]
        for r in hit.itertuples():
            key = (float(r.i_flex), float(r.i_ext))
            if key in seen:
                continue
            seen.add(key)
            cand.append((key[0], key[1], "working"))
    pts = {}
    for a, b, role in cand:
        pts[(a, b)] = (role, N_DT_WORKING)
        nbs = _g5_neighbors(a, b, 5.0)
        if 34.0 - 1e-9 <= a <= 42.0 + 1e-9 and 34.0 - 1e-9 <= b <= 42.0 + 1e-9:
            nbs = nbs + _g5_neighbors(a, b, 1.0)
        for nb in nbs:
            pts.setdefault(nb, ("boundary", N_DT_CONTROL))
    for a, b in DT_CONTROL_G5:
        pts.setdefault((a, b), ("control", N_DT_CONTROL))
    jobs = []
    k0 = 0
    for (a, b), (role, n) in sorted(pts.items()):
        for k in range(n):
            jobs.append(("dt", a, b, SEED_DT_NEW + k0 + k, DT_FINE_MS, STATIC_MS,
                         str(run), 1, "relative", -1.0, -1.0, role, n))
        k0 += n
    df = pd.DataFrame(jobs, columns=["stage", "i_flex", "i_ext", "noise_seed", "dt_ms",
                                     "duration_ms", "run_s", "save_tr", "noise_mode", "sf", "se",
                                     "dt_role", "n_dt"])
    df.drop(columns=["dt_role", "n_dt"]).to_csv(run / "raw" / "dt_jobs.csv", index=False)
    df.to_csv(run / "raw" / "dt_jobs_tagged.csv", index=False)
    return df


def compare(run) -> pd.DataFrame:
    fine = pd.read_csv(run / "raw" / "dt_runs.csv", low_memory=False)
    coarse = pd.read_csv(run / "05_processed" / "per_run_metrics.csv", low_memory=False)
    tagged = pd.read_csv(run / "raw" / "dt_jobs_tagged.csv")
    rows = []
    for (a, b), g in tagged.groupby(["i_flex", "i_ext"]):
        role = str(g.dt_role.iloc[0])
        aa = coarse[np.isclose(coarse.i_flex, a) & np.isclose(coarse.i_ext, b)
                    & np.isclose(pd.to_numeric(coarse.dt_ms, errors="coerce"), DT_MS)]
        bb = fine[np.isclose(fine.i_flex, a) & np.isclose(fine.i_ext, b)]
        rest = bool(len(aa) and str(aa.atlas_type.mode().iloc[0]) == "inactive") if len(aa) else False
        if len(aa) < 8 or len(bb) < 8:
            overall = "dt_not_applicable" if len(aa) < 8 else "dt_unresolved"
            rows.append({"i_flex": a, "i_ext": b, "dt_role": role, "overall": overall,
                         "reason": "too_few_runs", "n_coarse": len(aa), "n_fine": len(bb)})
            continue
        res = dt_compare_split(aa, bb, rest=rest)
        overall = str(res.get("overall", "fail"))
        status = "dt_pass" if overall in ("pass", "pass_rest") else "dt_unresolved"
        rows.append({"i_flex": a, "i_ext": b, "dt_role": role, "overall": status,
                     "continuous_status": res.get("continuous_status"),
                     "class_share_status": res.get("class_share_status"),
                     "n_coarse": len(aa), "n_fine": len(bb), "tol": TOL})
    out = pd.DataFrame(rows)
    out.to_csv(run / "05_processed" / "dt_validation.csv", index=False)
    return out


def apply_working_flag(run, dt: pd.DataFrame) -> None:
    fullp = run / "06_statistics" / "grid_cells_full_n.csv"
    lo_full = {}
    if fullp.exists():
        full = pd.read_csv(fullp)
        if "lo_antiphase_peaks" in full.columns:
            for r in full.itertuples():
                lo_full[(float(r.i_flex), float(r.i_ext))] = float(r.lo_antiphase_peaks)
    for name in ("grid5_cells.csv", "local_cells.csv"):
        p = run / "05_processed" / name
        if not p.exists():
            continue
        cells = pd.read_csv(p)
        cells["dt_status"] = "not_checked"
        cells["working_point"] = 0
        for _, r in dt.iterrows():
            m = np.isclose(cells.i_flex, r.i_flex) & np.isclose(cells.i_ext, r.i_ext)
            cells.loc[m, "dt_status"] = r.overall
        if "lo_antiphase_peaks" in cells.columns:
            lo = pd.to_numeric(cells.lo_antiphase_peaks, errors="coerce").to_numpy()
            if lo_full:
                alt = np.array([lo_full.get((float(a), float(b)), np.nan)
                                for a, b in zip(cells.i_flex, cells.i_ext)], float)
                lo = np.fmax(lo, alt)
            cells["working_point"] = (
                (lo >= 0.8) & (cells.dt_status.astype(str) == "dt_pass")
            ).astype(int)
        cells.to_csv(p, index=False)


def run_compare():
    run = current_run()
    dt = compare(run)
    apply_working_flag(run, dt)
    n_pass = int((dt.overall.astype(str) == "dt_pass").sum()) if len(dt) else 0
    n_fail = int((dt.overall.astype(str) == "dt_unresolved").sum()) if len(dt) else 0
    append_log(run, f"s08: dt_pass={n_pass} dt_unresolved={n_fail}")
    return dt


def main():
    run = current_run()
    plan = plan_jobs(run)
    write_json(run / "06_statistics" / "dt_plan.json", {
        "n_jobs": int(len(plan)), "control": [list(p) for p in DT_CONTROL_G5],
        "dt_fine_ms": DT_FINE_MS, "tol": TOL,
    })
    append_log(run, f"s08: planned dt jobs={len(plan)}")
    return plan


if __name__ == "__main__":
    main()
