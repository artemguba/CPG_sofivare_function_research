from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import ATLAS_TYPES, BOOT_N, MIXED_P, TOL, boot_seed
from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_g_final.stats import finite, mean_diff_ci, status_ci
from experiment.article1_muscle.common import newcombe_diff_ci, wilson_ci


def bootstrap_median_ci(x, n_boot: int = BOOT_N, seed: int = 1):
    x = finite(x)
    if x.size < 8:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    meds = np.array([np.median(rng.choice(x, size=x.size, replace=True)) for _ in range(n_boot)])
    return float(np.median(x)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def mean_ci(x):
    x = finite(x)
    if x.size < 8:
        return float("nan"), float("nan"), float("nan")
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(x.size))
    return m, m - 1.96 * se, m + 1.96 * se


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm on the finite p-values only. Undefined p are not replaced by 1 and do not count in n."""
    finite_idx = [i for i, p in enumerate(pvals) if np.isfinite(p)]
    n = len(finite_idx)
    adj = [float("nan")] * len(pvals)
    if n == 0:
        return adj
    order = sorted(finite_idx, key=lambda i: pvals[i])
    running = 0.0
    for rank, i in enumerate(order):
        a = min(1.0, (n - rank) * float(pvals[i]))
        running = max(running, a)
        adj[i] = running
    return adj


def apply_holm_by_protocol(contrasts: list[dict]) -> list[dict]:
    """Holm separately inside relative_noise and current_only_fixed_sigma."""
    by = {}
    for c in contrasts:
        by.setdefault(str(c.get("protocol") or c.get("holm_family") or ""), []).append(c)
    out = []
    for fam, items in by.items():
        defined = [c for c in items if np.isfinite(c.get("p_unadj", np.nan))]
        family_n = len(defined)
        adj_map = {}
        if defined:
            adj = holm_adjust([float(c["p_unadj"]) for c in defined])
            for c, a in zip(defined, adj):
                adj_map[id(c)] = a
        for c in items:
            rec = dict(c)
            rec["holm_family"] = fam
            rec["family_n"] = family_n
            if not np.isfinite(c.get("p_unadj", np.nan)):
                rec["p_holm"] = np.nan
                rec["status"] = "N/A"
                rec["holm_status"] = (
                    "p undefined; excluded from family size (not replaced by p=1); "
                    + str(c.get("na_reason") or "insufficient finite samples for two-sample z")
                )
            else:
                rec["p_holm"] = adj_map.get(id(c), np.nan)
                rec["status"] = "holm_within_protocol"
                rec["holm_status"] = (
                    "Holm within protocol family; 95% CI of the mean difference remains "
                    "descriptive and is not a Holm-adjusted CI"
                )
            out.append(rec)
    return out


def dt_compare_split(aa: pd.DataFrame, bb: pd.DataFrame, rest: bool = False) -> dict:
    rows = []
    class_st, cont_st = "pass", "pass"
    for kind in ATLAS_TYPES:
        k1, n1 = int((aa["atlas_type"] == kind).sum()), int(len(aa))
        k2, n2 = int((bb["atlas_type"] == kind).sum()), int(len(bb))
        d, lo, hi = newcombe_diff_ci(k1, n1, k2, n2)
        st = status_ci(lo, hi, TOL["p"])
        rows.append({"family": "class_share", "metric": f"p_{kind}", "diff": d, "lo": lo, "hi": hi,
                     "status": st, "n_a": n1, "n_b": n2})
        if st == "fail":
            class_st = "fail"
        elif st == "undefined" and class_st == "pass":
            class_st = "undefined"
    if rest:
        k1, n1 = int((aa["atlas_type"] == "inactive").sum()), int(len(aa))
        k2, n2 = int((bb["atlas_type"] == "inactive").sum()), int(len(bb))
        d, lo, hi = newcombe_diff_ci(k1, n1, k2, n2)
        st = status_ci(lo, hi, TOL["p"])
        rows.append({"family": "rest_class", "metric": "p_inactive", "diff": d, "lo": lo, "hi": hi,
                     "status": st, "n_a": n1, "n_b": n2})
        rest_st = st
        for col in ("freq_hz", "C", "phase_error_peaks_deg"):
            rows.append({"family": "continuous", "metric": col, "diff": float("nan"), "lo": float("nan"),
                         "hi": float("nan"), "status": "N/A_rest", "n_a": 0, "n_b": 0})
        overall = rest_st if rest_st == "pass" else rest_st
        return {"overall": overall, "continuous_status": "N/A_rest", "class_share_status": rest_st,
                "rest_class_status": rest_st, "rows": rows}
    for col, tol in (("freq_hz", TOL["freq_hz"]), ("C", TOL["C"]),
                     ("phase_error_peaks_deg", TOL["phase_error_deg"]),
                     ("pulse_width_flex_ms", TOL["width_ms"]),
                     ("pulse_width_ext_ms", TOL["width_ms"])):
        if col not in aa.columns:
            continue
        n_a, n_b = int(finite(aa[col]).size), int(finite(bb[col]).size)
        if n_a < 8 and n_b < 8:
            rows.append({"family": "continuous", "metric": col, "diff": float("nan"), "lo": float("nan"),
                         "hi": float("nan"), "status": "not_defined", "n_a": n_a, "n_b": n_b})
            continue
        d, lo, hi = mean_diff_ci(aa[col], bb[col])
        st = status_ci(lo, hi, tol)
        rows.append({"family": "continuous", "metric": col, "diff": d, "lo": lo, "hi": hi,
                     "status": st, "n_a": n_a, "n_b": n_b})
        if st == "fail":
            cont_st = "fail"
        elif st == "undefined" and cont_st == "pass":
            cont_st = "undefined"
    if class_st == "fail" or cont_st == "fail":
        overall = "fail"
    elif class_st == "undefined" or cont_st == "undefined":
        overall = "undefined"
    else:
        overall = "pass"
    return {"overall": overall, "continuous_status": cont_st, "class_share_status": class_st,
            "rest_class_status": "N/A", "rows": rows}


def agg_cells(df: pd.DataFrame, extra_keys: tuple[str, ...] = ()) -> pd.DataFrame:
    keys = [c for c in ("i_flex", "i_ext", "dt_ms", *extra_keys) if c in df.columns]
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        rec = {k: v for k, v in zip(keys, key)}
        n = int(len(g))
        rec["n_runs"] = n
        rec["n_unique"] = int(g["noise_seed"].nunique()) if "noise_seed" in g.columns else n
        counts = g["atlas_type"].value_counts() if "atlas_type" in g else pd.Series(dtype=int)
        ps = []
        for k in ATLAS_TYPES:
            c = int(counts.get(k, 0))
            lo, hi = wilson_ci(c, n) if n else (np.nan, np.nan)
            rec[f"k_{k}"] = c
            rec[f"p_{k}"] = c / n if n else np.nan
            rec[f"lo_{k}"] = lo
            rec[f"hi_{k}"] = hi
            ps.append(c / n if n else 0.0)
        rec["p_sum"] = float(sum(ps))
        rec["mode_type"] = counts.idxmax() if len(counts) else "inactive"
        rec["p_mode"] = float(counts.max() / n) if n and len(counts) else np.nan
        rec["mixed"] = int(rec["p_mode"] < MIXED_P) if n else 1
        bkey = "|".join(str(x) for x in key)
        rest = rec["mode_type"] == "inactive" and rec["p_mode"] >= 0.80
        for col, name in (("freq_hz", "freq"), ("C", "C"), ("phase_error_peaks_deg", "peak_err"),
                          ("pulse_width_flex_ms", "wflex"), ("pulse_width_ext_ms", "wext"),
                          ("duty_flex_pulse", "duty_flex"), ("duty_ext_pulse", "duty_ext")):
            if col not in g.columns:
                continue
            if rest and name in ("freq", "C", "peak_err"):
                rec[f"{name}_mean"] = rec[f"{name}_median"] = rec[f"{name}_lo"] = rec[f"{name}_hi"] = np.nan
                rec[f"{name}_status"] = "N/A_rest"
                continue
            med, lo, hi = bootstrap_median_ci(g[col].to_numpy(), seed=boot_seed(bkey + name))
            mu, mlo, mhi = mean_ci(g[col].to_numpy())
            rec[f"{name}_median"] = med
            rec[f"{name}_lo"] = lo
            rec[f"{name}_hi"] = hi
            rec[f"{name}_mean"] = mu
            rec[f"{name}_mean_lo"] = mlo
            rec[f"{name}_mean_hi"] = mhi
        rec["J_F"] = rec.get("i_flex")
        rec["J_E"] = rec.get("i_ext")
        rows.append(rec)
    return pd.DataFrame(rows)


def sensitivity_shares(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in (0.20, 0.25, 0.30):
        for pe in (20.0, 30.0, 40.0):
            alt = reclassify_frame(df, c_max=c, peak_err_max=pe)
            vc = alt["atlas_type"].value_counts(normalize=True)
            rows.append({"C_max": c, "peak_err_max": pe,
                         **{f"share_{k}": float(vc.get(k, 0)) for k in ATLAS_TYPES}})
    return pd.DataFrame(rows)
