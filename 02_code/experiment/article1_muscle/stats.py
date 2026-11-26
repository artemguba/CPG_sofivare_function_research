"""Statistics: Wilson CI, Holm, nested variance, paired bootstrap, McNemar."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from experiment.article1_muscle.common import wilson_ci


def nested_variance_components(df: pd.DataFrame, value: str, cluster: str) -> dict:
    sub = df[[value, cluster]].dropna()
    y = sub[value].to_numpy(dtype=float)
    if y.size < 4:
        return {"n": int(y.size), "sigma2_between": float("nan"), "sigma2_within": float("nan"), "icc": float("nan")}
    clusters = list(sub.groupby(cluster)[value])
    k = len(clusters)
    ns = np.array([len(g) for _, g in clusters], dtype=float)
    means = np.array([float(np.mean(g)) for _, g in clusters])
    grand = float(np.mean(y))
    ss_w = float(sum(np.sum((g.to_numpy(dtype=float) - m) ** 2) for (_, g), m in zip(clusters, means)))
    df_w = max(y.size - k, 1)
    ms_w = ss_w / df_w
    ss_b = float(np.sum(ns * (means - grand) ** 2))
    df_b = max(k - 1, 1)
    ms_b = ss_b / df_b
    n_bar = (np.sum(ns) - float(np.sum(ns**2) / np.sum(ns))) / df_b
    sigma2_w = ms_w
    sigma2_b = max(0.0, (ms_b - ms_w) / max(n_bar, 1e-12))
    icc = sigma2_b / (sigma2_b + sigma2_w) if (sigma2_b + sigma2_w) > 0 else float("nan")
    return {
        "n": int(y.size),
        "n_clusters": int(k),
        "mean": grand,
        "ms_between": ms_b,
        "ms_within": ms_w,
        "sigma2_between": sigma2_b,
        "sigma2_within": sigma2_w,
        "icc": icc,
        "note": "sigma2_between = max(0, (MS_b - MS_w)/n_bar); MS are not variance components.",
    }


def cluster_bootstrap_mean(values: np.ndarray, clusters: np.ndarray, n_boot: int = 4000, seed: int = 20261003) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    mask = np.isfinite(values)
    values, clusters = values[mask], clusters[mask]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    uniq = np.unique(clusters)
    grouped = [values[clusters == c] for c in uniq]
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(grouped), size=len(grouped))
        sample = np.concatenate([grouped[i] for i in pick])
        means.append(float(np.mean(sample)))
    return float(np.mean(values)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_mean_delta(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 20261003) -> dict:
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    d = b - a
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, d.size, size=d.size)
        boots.append(float(np.mean(d[pick])))
    return {
        "mean": float(np.mean(d)),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "n": int(d.size),
    }


def mcnemar_p(a: np.ndarray, b: np.ndarray) -> float:
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    if n01 + n10 == 0:
        return 1.0
    stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return float(chi2.sf(stat, 1))


def loop_area(i_vals: np.ndarray, y_up: np.ndarray, y_down: np.ndarray) -> float:
    order = np.argsort(i_vals)
    i_vals = np.asarray(i_vals, dtype=float)[order]
    y_up = np.asarray(y_up, dtype=float)[order]
    y_down = np.asarray(y_down, dtype=float)[order]
    mask = np.isfinite(i_vals) & np.isfinite(y_up) & np.isfinite(y_down)
    if np.count_nonzero(mask) < 2:
        return float("nan")
    return float(np.trapezoid(y_down[mask] - y_up[mask], i_vals[mask]))


def loop_area_abs(i_vals: np.ndarray, y_up: np.ndarray, y_down: np.ndarray) -> float:
    order = np.argsort(i_vals)
    i_vals = np.asarray(i_vals, dtype=float)[order]
    y_up = np.asarray(y_up, dtype=float)[order]
    y_down = np.asarray(y_down, dtype=float)[order]
    mask = np.isfinite(i_vals) & np.isfinite(y_up) & np.isfinite(y_down)
    if np.count_nonzero(mask) < 2:
        return float("nan")
    return float(np.trapezoid(np.abs(y_down[mask] - y_up[mask]), i_vals[mask]))


def permutation_mean_abs_delta(merged: pd.DataFrame, col_up: str, col_down: str, n_perm: int = 4000, seed: int = 20261003) -> dict:
    if merged.empty:
        return {"observed": float("nan"), "p": float("nan"), "n_perm": 0}
    obs = float(np.mean(np.abs(merged.groupby("i_target")[col_down].mean() - merged.groupby("i_target")[col_up].mean())))
    rng = np.random.default_rng(seed)
    up = merged[col_up].to_numpy(dtype=float)
    down = merged[col_down].to_numpy(dtype=float)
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


def stratified_onset_curve(df: pd.DataFrame, col_i: str, col_y: str, seeds_col: str) -> pd.DataFrame:
    rows = []
    for i, g in df.groupby(col_i):
        n = int(len(g))
        k = int(g[col_y].sum())
        lo, hi = wilson_ci(k, n)
        rows.append({"i_stim": float(i), "p": k / n if n else float("nan"), "k": k, "n": n, "ci_low": lo, "ci_high": hi, "n_seeds": int(g[seeds_col].nunique())})
    return pd.DataFrame(rows)


def bootstrap_i50_by_seed(df: pd.DataFrame, col_i: str, col_y: str, seed_col: str, n_boot: int = 2000) -> dict:
    curve = stratified_onset_curve(df, col_i, col_y, seed_col).sort_values("i_stim")
    dp = np.diff(curve["p"].to_numpy())
    monotone = bool(np.all(dp >= -0.05))
    if not monotone:
        return {"I50": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "monotone": False, "note": "Global logistic I50 withheld: p(I) is not monotone."}
    i_vals = curve["i_stim"].to_numpy()
    p_vals = curve["p"].to_numpy()
    if not (np.min(p_vals) <= 0.5 <= np.max(p_vals)):
        return {"I50": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "monotone": True, "note": "0.5 not crossed."}
    point = float(np.interp(0.5, p_vals, i_vals))
    rng = np.random.default_rng(20261003)
    boots = []
    seeds = df[seed_col].unique()
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        parts = [df[df[seed_col] == s] for s in pick]
        boot = pd.concat(parts, ignore_index=True)
        c = stratified_onset_curve(boot, col_i, col_y, seed_col).sort_values("i_stim")
        pv = c["p"].to_numpy()
        iv = c["i_stim"].to_numpy()
        if np.min(pv) <= 0.5 <= np.max(pv):
            boots.append(float(np.interp(0.5, pv, iv)))
    boots = np.asarray(boots)
    lo = float(np.percentile(boots, 2.5)) if boots.size else float("nan")
    hi = float(np.percentile(boots, 97.5)) if boots.size else float("nan")
    return {
        "I50": point,
        "ci_low": lo,
        "ci_high": hi,
        "monotone": True,
        "n_boot": n_boot,
        "note": "Empirical current where interpolated p crosses 0.5. Not a fitted logistic curve.",
    }
