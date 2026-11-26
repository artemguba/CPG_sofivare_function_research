"""TZ §2: J–ΔI band, optional upper edge to 60, refine ΔI / J."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_ext.analysis import aggregate, refine_di_values
from experiment.article1_g_ext.common import (
    DI_START,
    DT_MS,
    EXTEND_MAX_LOOPS,
    J_FINE,
    J_LIST,
    N_JOBS_DEFAULT,
    N_SURVEY,
    SEED0,
    STATIC_MS,
    append_log,
    currents_from_jd,
    incremental_jobs,
    write_json,
)
from experiment.article1_g_ext.jobs import job
from experiment.article1_g_ext.s00_setup import current_run


KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms")
KEY_POS = (0, 1, 2, 3, 4)


def _have(df: pd.DataFrame, i_f: float, i_e: float) -> bool:
    if df is None or df.empty:
        return False
    return bool(((np.isclose(df["i_flex"], i_f)) & (np.isclose(df["i_ext"], i_e))).any())


def _jobs_for_points(stage: str, pts, run) -> list[tuple]:
    jobs = []
    seen = set()
    for i_f, i_e in pts:
        key = (round(i_f, 6), round(i_e, 6))
        if key in seen:
            continue
        seen.add(key)
        for k in range(N_SURVEY):
            jobs.append((stage, i_f, i_e, SEED0["survey"] + k, DT_MS, STATIC_MS, str(run), 1))
    return jobs


def extend_di(agg: pd.DataFrame, j: float) -> list[float]:
    extra = []
    g = agg[np.isclose(agg["J"], j)].drop_duplicates("dI").sort_values("dI")
    if g.empty:
        return extra
    pos = g[g["dI"] >= 0]
    if len(pos):
        extreme = pos.iloc[-1]
        p = float(extreme["p_working"]) if np.isfinite(extreme["p_working"]) else 0.0
        pa = float(extreme["p_active"]) if np.isfinite(extreme.get("p_active", np.nan)) else 0.0
        if p >= 0.20 or pa >= 0.50:
            extra.append(round(float(extreme["dI"]) + 2.0, 6))
    neg = g[g["dI"] <= 0]
    if len(neg):
        extreme = neg.iloc[0]
        p = float(extreme["p_working"]) if np.isfinite(extreme["p_working"]) else 0.0
        pa = float(extreme["p_active"]) if np.isfinite(extreme.get("p_active", np.nan)) else 0.0
        if p >= 0.20 or pa >= 0.50:
            extra.append(round(float(extreme["dI"]) - 2.0, 6))
    return extra


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    survey = pd.read_csv(run / "raw" / "survey_all.csv")
    sagg = aggregate(survey)

    # upper edge
    edge = sagg[(sagg["i_flex"] >= 32) | (sagg["i_ext"] >= 32)]
    trigger = bool(len(edge) and (edge["p_working"].fillna(0) >= 0.20).any() and (
        ((np.isclose(edge["i_flex"], 40)) | (np.isclose(edge["i_ext"], 40))) & (edge[["i_flex", "i_ext"]].min(axis=1) >= 32)
    ).any()) if len(edge) else False
    # simpler trigger
    hi = sagg[(sagg["i_flex"] >= 36) & (sagg["i_ext"] >= 36)]
    trigger = bool(len(hi) and (hi["p_working"].fillna(0) >= 0.20).any())
    write_json(run / "06_statistics" / "upper_edge_trigger.json", {"trigger": trigger, "rule": "P_work>=0.20 at J near 36–40"})
    up_pts = []
    if trigger:
        for j in (40.0, 50.0, 60.0):
            for di in (0.0, 4.0, -4.0, 8.0, -8.0):
                pair = currents_from_jd(j, di)
                if pair and not _have(survey, *pair):
                    up_pts.append(pair)
    if up_pts:
        jobs = _jobs_for_points("upper12", up_pts, run)
        incremental_jobs(jobs, job, run / "raw" / "upper12_runs.csv", n_jobs, KEYS, key_pos=KEY_POS, chunk=72)

    # band
    band_pts = []
    for j in J_LIST:
        for di in DI_START:
            pair = currents_from_jd(j, float(di))
            if pair and not _have(survey, *pair):
                band_pts.append(pair)
    if band_pts:
        jobs = _jobs_for_points("band12", band_pts, run)
        incremental_jobs(jobs, job, run / "raw" / "band12_runs.csv", n_jobs, KEYS, key_pos=KEY_POS, chunk=72)

    def load_parts():
        files = ["survey_all.csv", "upper12_runs.csv", "band12_runs.csv", "band_extend12_runs.csv", "refine12_runs.csv"]
        parts = []
        for name in files:
            p = run / "raw" / name
            if p.exists() and p.stat().st_size > 0:
                parts.append(pd.read_csv(p))
        return pd.concat(parts, ignore_index=True, sort=False) if parts else pd.DataFrame()

    df = load_parts()
    agg = aggregate(df)

    # extend ΔI until a side boundary or the study-domain edge
    for _ in range(EXTEND_MAX_LOOPS):
        extra_pts = []
        for j in J_LIST:
            for di in extend_di(agg, j):
                pair = currents_from_jd(j, di)
                if pair and not _have(df, *pair):
                    extra_pts.append(pair)
        if not extra_pts:
            break
        jobs = _jobs_for_points("band12", extra_pts, run)
        incremental_jobs(jobs, job, run / "raw" / "band_extend12_runs.csv", n_jobs, KEYS, key_pos=KEY_POS, chunk=72)
        df = load_parts()
        agg = aggregate(df)

    extra_jd = refine_di_values(agg)
    for j in J_FINE:
        for di in (0.0, 2.0, -2.0):
            extra_jd.append((j, di))
    ref_pts = []
    for j, di in extra_jd:
        pair = currents_from_jd(j, di)
        if pair and not _have(df, *pair):
            ref_pts.append(pair)
    write_json(run / "06_statistics" / "refine_plan.json", {"n_extra": len(ref_pts), "jd": extra_jd[:80]})
    if ref_pts:
        jobs = _jobs_for_points("refine12", ref_pts, run)
        incremental_jobs(jobs, job, run / "raw" / "refine12_runs.csv", n_jobs, KEYS, key_pos=KEY_POS, chunk=72)
        df = load_parts()
        agg = aggregate(df)
    df.to_csv(run / "raw" / "all12_runs.csv", index=False)
    agg.to_csv(run / "05_processed" / "map12.csv", index=False)
    append_log(run, f"s03: 12-seed map rows={len(df)} points={len(agg)} upper={trigger} refine={len(ref_pts)}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
