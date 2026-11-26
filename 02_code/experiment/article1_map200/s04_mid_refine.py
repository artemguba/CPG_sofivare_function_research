"""0–80 step 5 (12 seeds), local refine 2 then 1, confirm60 cap 80."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_ext.analysis import aggregate
from experiment.article1_map200.common import (
    CONFIRM_CAP,
    DT_MS,
    GEXT_RUN,
    N_CONFIRM,
    N_MID,
    REFINE_CAP,
    SEED0,
    STATIC_MS,
    append_log,
    incremental_jobs,
    n_jobs_for_dt,
    write_json,
)
from experiment.article1_map200.jobs import job
from experiment.article1_map200.s00_setup import current_run


KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms")
KEY_POS = (0, 1, 2, 3, 4)


def _jobs(stage, pts, seed0, nseed, run, dt=DT_MS):
    jobs, seen = [], set()
    for i_f, i_e in pts:
        key = (round(float(i_f), 6), round(float(i_e), 6))
        if key in seen:
            continue
        seen.add(key)
        dtt = 0.0125 if max(key) >= 36.0 - 1e-9 else dt
        for k in range(nseed):
            jobs.append((stage, key[0], key[1], seed0 + k, dtt, STATIC_MS, str(run), 1))
    return jobs


def _have(df, i_f, i_e):
    if df is None or df.empty:
        return False
    return bool((np.isclose(df["i_flex"], i_f) & np.isclose(df["i_ext"], i_e)).any())


def mid_grid():
    v = np.round(np.arange(0.0, 80.0 + 1e-9, 5.0), 6)
    return [(float(a), float(b)) for a in v for b in v]


def maybe_reuse_archive(run) -> pd.DataFrame:
    j = run / "03_tests" / "comparability_gext.json"
    if not j.exists():
        return pd.DataFrame()
    import json
    meta = json.loads(j.read_text(encoding="utf-8"))
    if not meta.get("reuse_archive_confirm60"):
        return pd.DataFrame()
    src = GEXT_RUN / "raw" / "confirm60_runs.csv"
    if not src.exists():
        return pd.DataFrame()
    df = pd.read_csv(src, low_memory=False)
    df = df[(df["i_flex"] <= 60 + 1e-9) & (df["i_ext"] <= 60 + 1e-9)].copy()
    df["stage"] = "archive_confirm60"
    df["source"] = "archive_confirm60"
    df.to_csv(run / "raw" / "archive_confirm60.csv", index=False)
    return df


def refine_ie(agg: pd.DataFrame) -> list[tuple[float, float]]:
    extra = set()
    # neighbors on i_flex / i_ext for 0-80
    a = agg[(agg["i_flex"] <= 80.5) & (agg["i_ext"] <= 80.5)].copy()
    for axis, other in (("i_flex", "i_ext"), ("i_ext", "i_flex")):
        for val, g in a.groupby(other):
            g = g.sort_values(axis)
            if len(g) < 2:
                continue
            for i in range(len(g) - 1):
                x, y = g.iloc[i], g.iloc[i + 1]
                hit = False
                for thr in (0.20, 0.80):
                    pa, pb = x["p_working"], y["p_working"]
                    if np.isfinite(pa) and np.isfinite(pb) and ((pa <= thr <= pb) or (pb <= thr <= pa)):
                        hit = True
                ea, eb = x.get("phase_error_median_valid", np.nan), y.get("phase_error_median_valid", np.nan)
                if np.isfinite(ea) and np.isfinite(eb) and (ea - 30) * (eb - 30) <= 0:
                    hit = True
                if not hit:
                    continue
                lo, hi = float(x[axis]), float(y[axis])
                step = 2.0 if abs(hi - lo) > 2.5 else 1.0
                for t in np.round(np.arange(min(lo, hi) + step, max(lo, hi) - 1e-9, step), 2):
                    if axis == "i_flex":
                        extra.add((float(t), float(val)))
                    else:
                        extra.add((float(val), float(t)))
    out = [(a, b) for a, b in extra if 0 <= a <= 200 and 0 <= b <= 200]
    return out[:REFINE_CAP]


PRIORITY_CONFIRM = (
    (7.0, 7.0), (10.0, 10.0), (14.0, 14.0), (20.0, 20.0), (36.0, 36.0),
    (38.75, 33.25), (40.0, 40.0), (50.0, 50.0), (80.0, 80.0),
    (100.0, 100.0), (150.0, 150.0), (200.0, 200.0),
)


def confirm_pts(agg: pd.DataFrame) -> list[tuple[float, float]]:
    ordered: list[tuple[float, float]] = []
    seen: set[tuple[float, float]] = set()

    def add(i_f, i_e):
        key = (round(float(i_f), 6), round(float(i_e), 6))
        if key in seen or key[0] < 0 or key[1] < 0:
            return
        seen.add(key)
        ordered.append(key)

    for p in PRIORITY_CONFIRM:
        add(*p)
    g80 = agg[(agg["i_flex"] <= 80.5) & (agg["i_ext"] <= 80.5)]
    tmp = g80.copy()
    tmp["J"] = np.round(0.5 * (tmp["i_flex"] + tmp["i_ext"]), 3)
    for j, g in tmp.groupby("J"):
        g = g.sort_values("dI") if "dI" in g else g.sort_values("i_flex")
        ge = g["p_working"].to_numpy(float) >= 0.50
        if ge.any():
            i0, i1 = int(np.flatnonzero(ge)[0]), int(np.flatnonzero(ge)[-1])
            add(g.iloc[i0]["i_flex"], g.iloc[i0]["i_ext"])
            add(g.iloc[i1]["i_flex"], g.iloc[i1]["i_ext"])
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            for thr in (0.20, 0.80):
                if np.isfinite(a["p_working"]) and np.isfinite(b["p_working"]):
                    if (a["p_working"] <= thr <= b["p_working"]) or (b["p_working"] <= thr <= a["p_working"]):
                        add(a["i_flex"], a["i_ext"])
                        add(b["i_flex"], b["i_ext"])
    hi = agg[(agg["i_flex"] >= 80) | (agg["i_ext"] >= 80)]
    hi = hi[hi["p_working"].fillna(0) >= 0.2]
    for r in hi.sort_values("J").head(12).itertuples():
        add(r.i_flex, r.i_ext)
    return ordered[:CONFIRM_CAP]


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    nj = n_jobs_for_dt(DT_MS, n_jobs)
    survey = pd.read_csv(run / "raw" / "survey200_runs.csv") if (run / "raw" / "survey200_runs.csv").exists() else pd.DataFrame()
    arch = maybe_reuse_archive(run)

    mid = mid_grid()
    jobs = _jobs("mid80", mid, SEED0["mid"], N_MID, run)
    mdf = incremental_jobs(jobs, job, run / "raw" / "mid80_runs.csv", nj, KEYS, key_pos=KEY_POS, chunk=36)

    parts = [p for p in (survey, mdf, arch) if p is not None and len(p)]
    all_runs = pd.concat(parts, ignore_index=True, sort=False)
    agg = aggregate(all_runs)

    ref = refine_ie(agg)
    write_json(run / "06_statistics" / "refine_plan.json", {"n": len(ref), "pts": ref[:40]})
    if ref:
        rdf = incremental_jobs(_jobs("refine", ref, SEED0["mid"], N_MID, run), job, run / "raw" / "refine_runs.csv", nj, KEYS, key_pos=KEY_POS, chunk=36)
        all_runs = pd.concat([all_runs, rdf], ignore_index=True, sort=False)
        agg = aggregate(all_runs)

    # second pass step 1 near remaining 0.2/0.8 jumps of 2
    ref2 = [p for p in refine_ie(agg) if p not in set(ref)][:80]
    if ref2:
        rdf2 = incremental_jobs(_jobs("refine1", ref2, SEED0["mid"], N_MID, run), job, run / "raw" / "refine1_runs.csv", nj, KEYS, key_pos=KEY_POS, chunk=36)
        all_runs = pd.concat([all_runs, rdf2], ignore_index=True, sort=False)
        agg = aggregate(all_runs)

    conf = confirm_pts(agg)
    write_json(run / "06_statistics" / "confirm_plan.json", {"n": len(conf), "pts": conf})
    cdf = incremental_jobs(_jobs("confirm60", conf, SEED0["confirm"], N_CONFIRM, run), job, run / "raw" / "confirm60_runs.csv", nj, KEYS, key_pos=KEY_POS, chunk=36)
    if len(arch):
        cdf = pd.concat([cdf, arch], ignore_index=True, sort=False)
    all_runs = pd.concat([all_runs, cdf], ignore_index=True, sort=False)
    all_runs.to_csv(run / "raw" / "all_map_runs.csv", index=False)
    agg = aggregate(all_runs)
    agg.to_csv(run / "05_processed" / "map_all.csv", index=False)
    cagg = aggregate(cdf)
    cagg.to_csv(run / "05_processed" / "confirm_map.csv", index=False)
    append_log(run, f"s04: mid={len(mid)} refine={len(ref)}+{len(ref2)} confirm={len(conf)} points={len(agg)} n_jobs={nj}")


if __name__ == "__main__":
    main()
