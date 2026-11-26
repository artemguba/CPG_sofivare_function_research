"""CI helpers: difference CIs must sit inside tolerance to claim convergence."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_final.common import ATLAS_TYPES, TOL
from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_muscle.common import newcombe_diff_ci, wilson_ci


def finite(x) -> np.ndarray:
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


def mean_diff_ci(a, b) -> tuple[float, float, float]:
    a, b = finite(a), finite(b)
    if a.size < 8 or b.size < 8:
        return float("nan"), float("nan"), float("nan")
    d = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
    return d, d - 1.96 * se, d + 1.96 * se


def bootstrap_median_ci(x, n_boot: int = 800, seed: int = 1) -> tuple[float, float, float]:
    x = finite(x)
    if x.size < 8:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    meds = np.array([np.median(rng.choice(x, size=x.size, replace=True)) for _ in range(n_boot)])
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def status_ci(lo: float, hi: float, tol: float) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "undefined"
    if lo >= -tol and hi <= tol:
        return "pass"
    if (hi - lo) > 2.0 * tol:
        return "undefined"
    return "fail"


def dt_compare(aa: pd.DataFrame, bb: pd.DataFrame) -> dict:
    """aa = coarser dt, bb = finer. Independent samples."""
    rows = []
    overall = "pass"
    for kind in ATLAS_TYPES:
        k1, n1 = int((aa["atlas_type"] == kind).sum()), int(len(aa))
        k2, n2 = int((bb["atlas_type"] == kind).sum()), int(len(bb))
        d, lo, hi = newcombe_diff_ci(k1, n1, k2, n2)
        st = status_ci(lo, hi, TOL["p"])
        rows.append({"metric": f"p_{kind}", "diff": d, "lo": lo, "hi": hi, "status": st, "n_a": n1, "n_b": n2})
        if st != "pass":
            overall = "undefined" if overall == "pass" and st == "undefined" else ("fail" if st == "fail" else overall)
            if st == "undefined" and overall == "pass":
                overall = "undefined"
    for col, key, tol in (
        ("freq_hz", "freq_hz", TOL["freq_hz"]),
        ("C", "C", TOL["C"]),
        ("phase_error_peaks_deg", "phase_error_deg", TOL["phase_error_deg"]),
        ("pulse_width_flex_ms", "width_ms", TOL["width_ms"]),
        ("pulse_width_ext_ms", "width_ms", TOL["width_ms"]),
    ):
        if col not in aa.columns:
            continue
        n_a, n_b = int(finite(aa[col]).size), int(finite(bb[col]).size)
        if n_a < 8 and n_b < 8:
            rows.append({"metric": col, "diff": float("nan"), "lo": float("nan"), "hi": float("nan"),
                         "status": "not_defined", "n_a": n_a, "n_b": n_b})
            continue
        d, lo, hi = mean_diff_ci(aa[col], bb[col])
        st = status_ci(lo, hi, tol)
        rows.append({"metric": col, "diff": d, "lo": lo, "hi": hi, "status": st, "n_a": n_a, "n_b": n_b})
        if st == "fail":
            overall = "fail"
        elif st == "undefined" and overall == "pass":
            overall = "undefined"
    rest_a = int((aa["atlas_type"] == "inactive").sum()) if "atlas_type" in aa else 0
    rest_b = int((bb["atlas_type"] == "inactive").sum()) if "atlas_type" in bb else 0
    n1, n2 = int(len(aa)), int(len(bb))
    rest_share = (rest_a / n1 if n1 else np.nan, rest_b / n2 if n2 else np.nan)
    if n1 and n2 and rest_share[0] >= 0.80 and rest_share[1] >= 0.80:
        d, lo, hi = newcombe_diff_ci(rest_a, n1, rest_b, n2)
        st = status_ci(lo, hi, TOL["p"])
        rows.append({"metric": "p_inactive_rest", "diff": d, "lo": lo, "hi": hi, "status": st, "n_a": n1, "n_b": n2})
        if st == "pass" and overall in ("undefined", "pass"):
            overall = "pass_rest" if overall == "undefined" else "pass"
    return {"overall": overall, "rows": rows}


def agg_point(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = [c for c in ("i_flex", "i_ext", "dt_ms") if c in df.columns]
    for key, g in df.groupby(keys, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        rec = {k: v for k, v in zip(keys, key)}
        n = int(len(g))
        rec["n_runs"] = n
        counts = g["atlas_type"].value_counts() if "atlas_type" in g else pd.Series(dtype=int)
        for k in ATLAS_TYPES:
            c = int(counts.get(k, 0))
            lo, hi = wilson_ci(c, n) if n else (np.nan, np.nan)
            rec[f"k_{k}"] = c
            rec[f"p_{k}"] = c / n if n else np.nan
            rec[f"lo_{k}"] = lo
            rec[f"hi_{k}"] = hi
        rec["mode_type"] = counts.idxmax() if len(counts) else "inactive"
        rec["p_mode"] = float(counts.max() / n) if n and len(counts) else np.nan
        rec["mixed"] = int(rec["p_mode"] < 0.70) if n else 1
        for col, name in (("freq_hz", "freq"), ("C", "C"), ("phase_error_peaks_deg", "peak_err"),
                          ("pulse_width_flex_ms", "wflex"), ("pulse_width_ext_ms", "wext"),
                          ("duty_flex_pulse", "duty_flex"), ("duty_ext_pulse", "duty_ext")):
            if col not in g.columns:
                continue
            med, lo, hi = bootstrap_median_ci(g[col].to_numpy(), seed=hash(str(key)) % 10_000)
            rec[f"{name}_median"] = med
            rec[f"{name}_lo"] = lo
            rec[f"{name}_hi"] = hi
        rec["J"] = 0.5 * (rec["i_flex"] + rec["i_ext"])
        rec["D"] = 0.5 * (rec["i_flex"] - rec["i_ext"])
        rows.append(rec)
    return pd.DataFrame(rows)


def sensitivity_shares(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in (0.20, 0.25, 0.30):
        for pe in (20.0, 30.0, 40.0):
            alt = reclassify_frame(df, c_max=c, peak_err_max=pe)
            vc = alt["atlas_type"].value_counts(normalize=True)
            rows.append({"C_max": c, "peak_err_max": pe, **{f"share_{k}": float(vc.get(k, 0)) for k in ATLAS_TYPES}})
    return pd.DataFrame(rows)
