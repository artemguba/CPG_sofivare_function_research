"""Factorial 2x2 by stage; independent CIs unless matched seeds justify pairing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_final.common import ATLAS_TYPES, append_log, write_json
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.stats import agg_point, bootstrap_median_ci, mean_diff_ci
from experiment.article1_muscle.common import newcombe_diff_ci, wilson_ci

BRANCHES = {
    "fe": {
        "Iold_Sold": "fact_fe_Iold_Sold",
        "Inew_Sold": "fact_fe_Inew_Sold",
        "Iold_Snew": "fact_fe_Iold_Snew",
        "Inew_Snew": "fact_fe_Inew_Snew",
        "I_old": (120.0, 120.0), "I_new": (190.0, 50.0),
        "S_old": (6.0, 6.0), "S_new": (9.5, 2.5),
    },
    "ef": {
        "Iold_Sold": "fact_ef_Iold_Sold",
        "Inew_Sold": "fact_ef_Inew_Sold",
        "Iold_Snew": "fact_ef_Iold_Snew",
        "Inew_Snew": "fact_ef_Inew_Snew",
        "I_old": (120.0, 120.0), "I_new": (50.0, 190.0),
        "S_old": (6.0, 6.0), "S_new": (2.5, 9.5),
    },
}
METRICS = (
    ("freq_hz", "freq"), ("C", "C"), ("phase_error_peaks_deg", "peak_err"),
    ("pulse_width_flex_ms", "wflex"), ("pulse_width_ext_ms", "wext"),
    ("duty_flex_pulse", "duty_flex"), ("duty_ext_pulse", "duty_ext"),
)


def _spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8:
        return float("nan")
    ra, rb = pd.Series(a[m]).rank().to_numpy(), pd.Series(b[m]).rank().to_numpy()
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _cell_summary(g: pd.DataFrame, branch: str, cond: str) -> dict:
    rec = {"branch": branch, "condition": cond, "stage": str(g["stage"].iloc[0]) if "stage" in g else cond,
           "n": int(len(g)), "i_flex": float(g["i_flex"].iloc[0]), "i_ext": float(g["i_ext"].iloc[0]),
           "noise_sigma_flex": float(g["noise_sigma_flex"].iloc[0]) if "noise_sigma_flex" in g else np.nan,
           "noise_sigma_ext": float(g["noise_sigma_ext"].iloc[0]) if "noise_sigma_ext" in g else np.nan}
    for col, name in METRICS:
        if col not in g.columns:
            continue
        seed = (int(abs(rec["i_flex"]) + abs(rec["i_ext"])) * 17 + len(cond)) % 10_000
        med, lo, hi = bootstrap_median_ci(g[col].to_numpy(), seed=seed)
        rec[f"{name}_median"] = med
        rec[f"{name}_lo"] = lo
        rec[f"{name}_hi"] = hi
    counts = g["atlas_type"].value_counts() if "atlas_type" in g else pd.Series(dtype=int)
    n = rec["n"]
    for k in ATLAS_TYPES:
        c = int(counts.get(k, 0))
        lo, hi = wilson_ci(c, n) if n else (np.nan, np.nan)
        rec[f"k_{k}"] = c
        rec[f"p_{k}"] = c / n if n else np.nan
        rec[f"lo_{k}"] = lo
        rec[f"hi_{k}"] = hi
    rec["mode_type"] = counts.idxmax() if len(counts) else ""
    return rec


def _effect(a: pd.DataFrame, b: pd.DataFrame, label: str, paired: bool) -> list[dict]:
    rows = []
    for col, name in METRICS:
        if col not in a.columns or col not in b.columns:
            continue
        if paired and "noise_seed" in a.columns and "noise_seed" in b.columns:
            m = a.merge(b, on="noise_seed", suffixes=("_a", "_b"))
            d = pd.to_numeric(m[f"{col}_a"], errors="coerce") - pd.to_numeric(m[f"{col}_b"], errors="coerce")
            d = d[np.isfinite(d)]
            if len(d) >= 8:
                se = float(d.std(ddof=1) / np.sqrt(len(d)))
                mu = float(d.mean())
                lo, hi = mu - 1.96 * se, mu + 1.96 * se
            else:
                mu, lo, hi = mean_diff_ci(a[col], b[col])
        else:
            mu, lo, hi = mean_diff_ci(a[col], b[col])
        rows.append({"contrast": label, "metric": name, "diff": mu, "lo": lo, "hi": hi,
                     "paired": int(paired), "n_a": int(len(a)), "n_b": int(len(b))})
    for k in ATLAS_TYPES:
        k1, n1 = int((a["atlas_type"] == k).sum()), int(len(a))
        k2, n2 = int((b["atlas_type"] == k).sum()), int(len(b))
        d, lo, hi = newcombe_diff_ci(k1, n1, k2, n2)
        rows.append({"contrast": label, "metric": f"p_{k}", "diff": d, "lo": lo, "hi": hi,
                     "paired": 0, "n_a": n1, "n_b": n2})
    return rows


def main() -> None:
    run = current_run()
    p = run / "05_processed" / "factorial_runs.csv"
    df = pd.read_csv(p, low_memory=False)
    cells, effects, pair_info = [], [], []
    for br, spec in BRANCHES.items():
        gmap = {cond: df[df["stage"] == st] for cond, st in spec.items()
                if cond in ("Iold_Sold", "Inew_Sold", "Iold_Snew", "Inew_Snew")}
        for cond, g in gmap.items():
            if len(g):
                cells.append(_cell_summary(g, br, cond))
        # pairing: same seed exists in all four, but noise path changes with σ and I
        sold = gmap.get("Iold_Sold", pd.DataFrame())
        snew = gmap.get("Inew_Sold", pd.DataFrame())
        rho = float("nan")
        if len(sold) and len(snew) and "noise_seed" in sold.columns:
            m = sold.merge(snew, on="noise_seed", suffixes=("_a", "_b"))
            rho = _spearman(m.get("C_a"), m.get("C_b")) if "C_a" in m else float("nan")
        paired = bool(np.isfinite(rho) and abs(rho) >= 0.50)
        pair_info.append({"branch": br, "spearman_C_IoldSold_vs_InewSold": rho, "use_paired": paired,
                          "note": "same seed does not share the noise trajectory when I or sigma differ"})
        # ΔI at fixed noise
        effects += _effect(gmap.get("Inew_Sold", pd.DataFrame()), gmap.get("Iold_Sold", pd.DataFrame()),
                           f"{br}:ΔI|Sold", paired)
        effects += _effect(gmap.get("Inew_Snew", pd.DataFrame()), gmap.get("Iold_Snew", pd.DataFrame()),
                           f"{br}:ΔI|Snew", paired)
        # Δnoise at fixed I
        effects += _effect(gmap.get("Iold_Snew", pd.DataFrame()), gmap.get("Iold_Sold", pd.DataFrame()),
                           f"{br}:ΔS|Iold", paired)
        effects += _effect(gmap.get("Inew_Snew", pd.DataFrame()), gmap.get("Inew_Sold", pd.DataFrame()),
                           f"{br}:ΔS|Inew", paired)
        # interaction on C: (Inew_Snew - Iold_Snew) - (Inew_Sold - Iold_Sold), independent
        def med(g, col="C"):
            x = pd.to_numeric(g[col], errors="coerce") if col in g else pd.Series(dtype=float)
            return bootstrap_median_ci(x.to_numpy()) if len(x) else (np.nan, np.nan, np.nan)
        # mean interaction via mean_diff of diffs if paired else note independent
        a = gmap.get("Inew_Snew", pd.DataFrame())
        b = gmap.get("Iold_Snew", pd.DataFrame())
        c = gmap.get("Inew_Sold", pd.DataFrame())
        d = gmap.get("Iold_Sold", pd.DataFrame())
        d1, lo1, hi1 = mean_diff_ci(a["C"], b["C"]) if len(a) and len(b) else (np.nan, np.nan, np.nan)
        d0, lo0, hi0 = mean_diff_ci(c["C"], d["C"]) if len(c) and len(d) else (np.nan, np.nan, np.nan)
        inter = d1 - d0 if np.isfinite(d1) and np.isfinite(d0) else np.nan
        se = np.sqrt((((hi1 - lo1) / 3.92) ** 2 + ((hi0 - lo0) / 3.92) ** 2)) if np.isfinite(d1) and np.isfinite(d0) else np.nan
        effects.append({"contrast": f"{br}:interaction_C", "metric": "C", "diff": inter,
                        "lo": inter - 1.96 * se if np.isfinite(se) else np.nan,
                        "hi": inter + 1.96 * se if np.isfinite(se) else np.nan,
                        "paired": 0, "n_a": int(len(a)), "n_b": int(len(d))})

    ctrl = df[df["stage"].astype(str).isin(("sens_off", "sens_abs005"))]
    ctrl_rows = []
    if len(ctrl):
        for (st, a, b), g in ctrl.groupby(["stage", "i_flex", "i_ext"]):
            ctrl_rows.append(_cell_summary(g, "control", f"{st}|({a:g},{b:g})"))

    pd.DataFrame(cells).to_csv(run / "06_statistics" / "factorial_2x2_cells.csv", index=False)
    pd.DataFrame(effects).to_csv(run / "06_statistics" / "factorial_effects.csv", index=False)
    pd.DataFrame(ctrl_rows).to_csv(run / "06_statistics" / "factorial_noise_controls.csv", index=False)
    write_json(run / "06_statistics" / "factorial_pairing.json", pair_info)
    # also rewrite factorial_points as the 2x2 cells (not pooled)
    pd.DataFrame(cells).to_csv(run / "05_processed" / "factorial_points.csv", index=False)
    append_log(run, f"s10: factorial cells={len(cells)} pairing={pair_info}")


if __name__ == "__main__":
    main()
