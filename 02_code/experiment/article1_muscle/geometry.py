"""Geometry of the muscle working region. Never substitutes (14, 14) pA as centre."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import P_NOMINAL, wilson_ci


def _nanmean(series) -> float:
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if x.size else float("nan")


def aggregate_points(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (i_flex, i_ext), g in per_seed.groupby(["i_flex", "i_ext"]):
        n = int(len(g))
        n_valid = int(g["muscle_valid_plv"].sum()) if "muscle_valid_plv" in g.columns else n
        k_m = int(g["muscle_working"].sum())
        lom, him = wilson_ci(k_m, n)
        rows.append(
            {
                "i_flex": float(i_flex),
                "i_ext": float(i_ext),
                "n_seeds": n,
                "n_valid_muscle": n_valid,
                "k_muscle_working": k_m,
                "p_muscle": k_m / n if n else float("nan"),
                "p_muscle_ci_low": lom,
                "p_muscle_ci_high": him,
                "strict_core": int(lom >= P_NOMINAL),
                "nominal_work": int((k_m / n if n else 0) >= P_NOMINAL),
                "phase_error_muscle_mean": _nanmean(g["muscle_phase_error_180"]),
                "plv_muscle_mean": _nanmean(g["muscle_plv"]),
                "freq_muscle_mean": _nanmean(g["muscle_freq_hz"]),
                "coact_muscle_mean": _nanmean(g["muscle_coactivation"]),
                "duty_muscle_mean": _nanmean(g["muscle_duty"]),
                "amp_muscle_mean": _nanmean(0.5 * (g["muscle_amp_flex"] + g["muscle_amp_ext"])),
                "disagree_hilbert_peak_rate": float(np.mean(g["muscle_hilbert_peak_disagree"])) if "muscle_hilbert_peak_disagree" in g.columns else float("nan"),
                "seed_success_sd": float(np.std(g["muscle_working"])),
            }
        )
    return pd.DataFrame(rows)


def pick_point(df: pd.DataFrame, region: str) -> tuple[float, float] | None:
    """Return a real map point of the requested class. Never invents (14, 14) pA."""
    if df is None or df.empty or "region_class" not in df.columns:
        return None
    sub = df[df["region_class"] == region]
    if sub.empty and region == "center" and "strict_core" in df.columns:
        sub = df[df["strict_core"] == 1]
    if sub.empty:
        return None
    if region == "exterior":
        sub = sub.sort_values(["p_muscle", "dist_to_center"] if "dist_to_center" in sub.columns else ["p_muscle"])
    elif "dist_to_center" in sub.columns and sub["dist_to_center"].notna().any():
        sub = sub.sort_values("dist_to_center")
    row = sub.iloc[0]
    return float(row.i_flex), float(row.i_ext)


def classify_points(agg: pd.DataFrame) -> pd.DataFrame:
    df = agg.copy()
    work = df[df["strict_core"] == 1]
    if len(work):
        cx = float(work["i_flex"].mean())
        cy = float(work["i_ext"].mean())
        source = "strict_core_mean"
    else:
        work_n = df[df["nominal_work"] == 1]
        if len(work_n):
            cx = float(work_n["i_flex"].mean())
            cy = float(work_n["i_ext"].mean())
            source = "nominal_mean"
        else:
            cx = float("nan")
            cy = float("nan")
            source = "undefined_no_working_class"
    coords = {(round(float(r.i_flex), 2), round(float(r.i_ext), 2)): float(r.p_muscle) for r in df.itertuples()}
    uniq = np.sort(df["i_flex"].unique())
    diffs = np.diff(uniq)
    diffs = diffs[diffs > 0]
    step = float(np.min(diffs)) if diffs.size else 1.0
    neigh = [(-step, 0), (step, 0), (0, -step), (0, step), (-step, -step), (-step, step), (step, -step), (step, step)]
    labels, dists, geom = [], [], []
    for r in df.itertuples():
        key = (round(float(r.i_flex), 2), round(float(r.i_ext), 2))
        d = float(np.hypot(r.i_flex - cx, r.i_ext - cy)) if np.isfinite(cx) else float("nan")
        dists.append(d)
        ok = fail = 0
        for dx, dy in neigh:
            nb = (round(key[0] + dx, 2), round(key[1] + dy, 2))
            if nb not in coords:
                continue
            if coords[nb] >= P_NOMINAL:
                ok += 1
            else:
                fail += 1
        geom.append(int(ok > 0 and fail > 0))
        if r.strict_core == 1 and np.isfinite(d) and d <= 3.0:
            labels.append("center")
        elif r.nominal_work == 1 and ok >= 4:
            labels.append("interior")
        elif r.nominal_work == 1:
            labels.append("boundary")
        elif float(r.p_muscle) >= 0.50:
            labels.append("near_boundary")
        else:
            labels.append("exterior")
    df["region_class"] = labels
    df["dist_to_center"] = dists
    df["geometric_boundary"] = geom
    df["center_i_flex"] = cx
    df["center_i_ext"] = cy
    df["center_source"] = source
    return df
