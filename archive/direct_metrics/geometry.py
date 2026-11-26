"""Geometry of the working region from seed-wise success probability."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_direct.common import wilson_ci

def _nanmean(series) -> float:
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if x.size else float("nan")


SUCCESS_LEVEL = 0.80
BOUNDARY_LEVEL = 0.50


def aggregate_points(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (i_flex, i_ext), g in per_seed.groupby(["i_flex", "i_ext"]):
        n = int(len(g))
        k_j = int(g["joint_working"].sum())
        k_c = int(g["cpg_working"].sum())
        k_m = int(g["muscle_working"].sum())
        lo, hi = wilson_ci(k_j, n)
        p_j = k_j / n if n else float("nan")
        rows.append(
            {
                "i_flex": float(i_flex),
                "i_ext": float(i_ext),
                "n_seeds": n,
                "p_joint": p_j,
                "p_joint_ci_low": lo,
                "p_joint_ci_high": hi,
                "p_cpg": k_c / n if n else float("nan"),
                "p_muscle": k_m / n if n else float("nan"),
                "phase_error_cpg_mean": _nanmean(g["cpg_phase_error_used"]),
                "phase_error_muscle_mean": _nanmean(g["muscle_phase_error_used"]),
                "plv_cpg_mean": _nanmean(g["cpg_plv"]),
                "plv_muscle_mean": _nanmean(g["muscle_plv"]),
                "freq_cpg_mean": _nanmean(g["cpg_freq_hz"]),
                "freq_muscle_mean": _nanmean(g["muscle_freq_hz"]),
                "cv_muscle_mean": _nanmean(g["muscle_cv_isi"]),
                "alternation_muscle_mean": _nanmean(g["muscle_alternation"]),
                "agree_rate": float(np.mean(g["cpg_muscle_agree"])),
                "seed_success_sd": float(np.std(g["joint_working"])),
                "n_mismatch": int((g["mismatch_type"] != "agree").sum()),
            }
        )
    return pd.DataFrame(rows)


def classify_points(agg: pd.DataFrame, success_level: float = SUCCESS_LEVEL) -> pd.DataFrame:
    df = agg.copy()
    work = df[df["p_joint"] >= success_level]
    if len(work):
        cx = float(work["i_flex"].mean())
        cy = float(work["i_ext"].mean())
    else:
        cx = cy = 14.0
    coords = {
        (round(float(r.i_flex), 2), round(float(r.i_ext), 2)): float(r.p_joint)
        for r in df.itertuples()
    }
    uniq = np.sort(df["i_flex"].unique())
    diffs = np.diff(uniq)
    diffs = diffs[diffs > 0]
    step = float(np.min(diffs)) if diffs.size else 1.0
    neigh = [
        (-step, 0.0),
        (step, 0.0),
        (0.0, -step),
        (0.0, step),
        (-step, -step),
        (-step, step),
        (step, -step),
        (step, step),
    ]
    labels = []
    dists = []
    n_ok = []
    n_fail = []
    real_boundary = []
    for r in df.itertuples():
        key = (round(float(r.i_flex), 2), round(float(r.i_ext), 2))
        d = float(np.hypot(r.i_flex - cx, r.i_ext - cy))
        dists.append(d)
        ok = fail = 0
        for dx, dy in neigh:
            nb = (round(key[0] + dx, 2), round(key[1] + dy, 2))
            if nb not in coords:
                continue
            if coords[nb] >= success_level:
                ok += 1
            else:
                fail += 1
        n_ok.append(ok)
        n_fail.append(fail)
        p = float(r.p_joint)
        pe = float(r.phase_error_muscle_mean)
        pe_ok = (not np.isfinite(pe)) or pe <= 25.0
        has_both = ok > 0 and fail > 0
        if p >= success_level and d <= 3.0 and r.seed_success_sd <= 0.25 and pe_ok:
            labels.append("center")
            real_boundary.append(int(has_both))
        elif p >= success_level and ok >= 4:
            labels.append("interior")
            real_boundary.append(int(has_both))
        elif p >= success_level:
            labels.append("boundary")
            real_boundary.append(int(has_both))
        elif p >= BOUNDARY_LEVEL:
            labels.append("near_boundary")
            real_boundary.append(int(has_both))
        else:
            labels.append("exterior")
            real_boundary.append(int(has_both and 0.2 <= p <= 0.8))
    df["region_class"] = labels
    df["dist_to_center"] = dists
    df["n_success_neighbors"] = n_ok
    df["n_fail_neighbors"] = n_fail
    df["geometric_boundary"] = real_boundary
    df["center_i_flex"] = cx
    df["center_i_ext"] = cy
    df["success_level"] = success_level
    return df
