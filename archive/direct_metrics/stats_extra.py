"""Permutation tests, loop area and nested variance without statsmodels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def nested_variance(df: pd.DataFrame, value: str, cluster: str) -> dict:
    sub = df[[value, cluster]].dropna()
    y = sub[value].to_numpy(dtype=float)
    if y.size < 4:
        return {"n": int(y.size), "mean": float("nan"), "var_between": float("nan"), "var_within": float("nan")}
    grand = float(np.mean(y))
    ss_w = 0.0
    ss_b = 0.0
    n_cl = 0
    for _, g in sub.groupby(cluster):
        yy = g[value].to_numpy(dtype=float)
        if yy.size == 0:
            continue
        n_cl += 1
        m = float(np.mean(yy))
        ss_w += float(np.sum((yy - m) ** 2))
        ss_b += float(yy.size * (m - grand) ** 2)
    df_b = max(n_cl - 1, 1)
    df_w = max(y.size - n_cl, 1)
    return {
        "n": int(y.size),
        "n_clusters": int(n_cl),
        "mean": grand,
        "var_between": ss_b / df_b,
        "var_within": ss_w / df_w,
        "note": "One-way random-effect decomposition; cluster is the nested unit.",
    }


def loop_area(i_vals: np.ndarray, p_up: np.ndarray, p_down: np.ndarray) -> float:
    order = np.argsort(i_vals)
    i_vals = np.asarray(i_vals, dtype=float)[order]
    p_up = np.asarray(p_up, dtype=float)[order]
    p_down = np.asarray(p_down, dtype=float)[order]
    mask = np.isfinite(i_vals) & np.isfinite(p_up) & np.isfinite(p_down)
    if np.count_nonzero(mask) < 2:
        return float("nan")
    return float(np.trapezoid(np.abs(p_down[mask] - p_up[mask]), i_vals[mask]))


def permutation_mean_abs_delta(
    merged: pd.DataFrame,
    n_perm: int = 4000,
    seed: int = 20261001,
) -> dict:
    if merged.empty:
        return {"observed": float("nan"), "p": float("nan"), "n_perm": 0}
    obs = float(
        np.mean(
            np.abs(
                merged.groupby("i_target")["joint_working_down"].mean()
                - merged.groupby("i_target")["joint_working_up"].mean()
            )
        )
    )
    rng = np.random.default_rng(seed)
    up = merged["joint_working_up"].to_numpy(dtype=float)
    down = merged["joint_working_down"].to_numpy(dtype=float)
    targets = merged["i_target"].to_numpy()
    count = 0
    for _ in range(n_perm):
        swap = rng.random(up.size) < 0.5
        a = np.where(swap, down, up)
        b = np.where(swap, up, down)
        tmp = pd.DataFrame({"i_target": targets, "a": a, "b": b})
        stat = float(np.mean(np.abs(tmp.groupby("i_target")["b"].mean() - tmp.groupby("i_target")["a"].mean())))
        if stat >= obs - 1e-15:
            count += 1
    return {"observed": obs, "p": (count + 1) / (n_perm + 1), "n_perm": n_perm}
