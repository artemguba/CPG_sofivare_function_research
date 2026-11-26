from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RUN = (
    ROOT
    / "article1_additional_analysis_review"
    / "article1_additional_analysis"
    / "20260924_140904_b6e22e42d245"
)


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, pvalues[index] * (len(pvalues) - rank))
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def spearman(x: pd.Series | np.ndarray, y: pd.Series | np.ndarray) -> float:
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(frame) < 3:
        return float("nan")
    return float(frame["x"].rank(method="average").corr(frame["y"].rank(method="average")))


def permutation_p_spearman(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    n_perm: int = 5000,
    seed: int = 20260924,
) -> float:
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    observed = abs(spearman(frame["x"], frame["y"]))
    rng = np.random.default_rng(seed)
    values = frame["y"].to_numpy(copy=True)
    extreme = 0
    for _ in range(n_perm):
        shuffled = rng.permutation(values)
        extreme += abs(spearman(frame["x"], shuffled)) >= observed
    return float((extreme + 1) / (n_perm + 1))


def friedman_stat(matrix: np.ndarray) -> float:
    ranks = pd.DataFrame(matrix).rank(axis=1, method="average").to_numpy(float)
    n, k = ranks.shape
    sums = ranks.sum(axis=0)
    return float(12.0 / (n * k * (k + 1.0)) * np.sum(sums**2) - 3.0 * n * (k + 1.0))


def friedman_permutation_p(
    matrix: np.ndarray,
    n_perm: int = 20000,
    seed: int = 20260924,
) -> tuple[float, float]:
    observed = friedman_stat(matrix)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n_perm):
        permuted = np.vstack([rng.permutation(row) for row in matrix])
        extreme += friedman_stat(permuted) >= observed - 1e-12
    return observed, float((extreme + 1) / (n_perm + 1))


def wilcoxon_exact_p(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    diff = np.asarray(second, dtype=float) - np.asarray(first, dtype=float)
    diff = diff[np.isfinite(diff) & (diff != 0)]
    if not diff.size:
        return 0.0, 1.0
    ranks = pd.Series(np.abs(diff)).rank(method="average").to_numpy(float)
    observed = abs(float(np.sum(ranks[diff > 0]) - np.sum(ranks) / 2.0))
    n = len(diff)
    totals = np.arange(1 << n, dtype=np.uint64)
    positive = np.zeros(len(totals), dtype=float)
    for index, rank in enumerate(ranks):
        positive += ((totals >> np.uint64(index)) & np.uint64(1)).astype(float) * rank
    deviations = np.abs(positive - np.sum(ranks) / 2.0)
    p_value = float(np.mean(deviations >= observed - 1e-12))
    return float(np.sum(ranks[diff > 0])), p_value


def cluster_bootstrap_spearman(
    data: pd.DataFrame,
    metric: str,
    n_boot: int = 1000,
    seed: int = 20260924,
) -> tuple[float, float]:
    grouped = [group for _, group in data.groupby(["i_flex", "i_ext"], sort=False)]
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_boot):
        sample = pd.concat(
            [grouped[index] for index in rng.integers(0, len(grouped), len(grouped))],
            ignore_index=True,
        )
        rho = spearman(sample["M"], sample[metric])
        if np.isfinite(rho):
            values.append(float(rho))
    return tuple(np.percentile(values, [2.5, 97.5]).tolist())


def frame_equal(left: Path, right: Path) -> bool:
    a = pd.read_csv(left)
    b = pd.read_csv(right)
    if list(a.columns) != list(b.columns) or a.shape != b.shape:
        return False
    return bool(a.equals(b))


def main() -> None:
    output: dict[str, object] = {"run": str(RUN)}

    raw_processed_pairs = [
        "direct_metrics_per_seed.csv",
        "hysteresis_staircase.csv",
        "reachability_from_rest.csv",
        "reachability_pairs.csv",
        "stability_basin.csv",
        "stability_onset.csv",
        "stability_perturb.csv",
    ]
    output["raw_processed_exact_equal"] = {
        name: frame_equal(RUN / "raw" / name, RUN / "processed" / name)
        for name in raw_processed_pairs
    }

    direct = pd.read_csv(RUN / "processed" / "direct_metrics_per_seed.csv")
    direct_result: dict[str, object] = {
        "shape": list(direct.shape),
        "points": int(direct[["i_flex", "i_ext"]].drop_duplicates().shape[0]),
        "seeds": int(direct["seed"].nunique()),
        "duplicate_point_seed": int(direct.duplicated(["i_flex", "i_ext", "seed"]).sum()),
        "phase_nonmissing": int(direct["phase_abs_from_180"].notna().sum()),
        "anti_phase_true": int((direct["anti_phase_cpg"] == 1).sum()),
        "plv_range": [float(direct["plv_cpg"].min()), float(direct["plv_cpg"].max())],
    }
    correlations = []
    point_mean = direct.groupby(["i_flex", "i_ext"], as_index=False).mean(numeric_only=True)
    for metric in ["freq_mean_hz", "duty_mean", "cv_isi_mean", "plv_cpg", "amp_balance"]:
        run_rho = spearman(direct["M"], direct[metric])
        point_rho = spearman(point_mean["M"], point_mean[metric])
        ci_low, ci_high = cluster_bootstrap_spearman(direct, metric)
        correlations.append(
            {
                "metric": metric,
                "rho_run": run_rho,
                "rho_point_mean": point_rho,
                "p_point_mean_permutation": permutation_p_spearman(
                    point_mean["M"], point_mean[metric]
                ),
                "cluster_boot_ci95": [float(ci_low), float(ci_high)],
            }
        )
    direct_result["correlations"] = correlations
    direct_result["agreement"] = {
        "both": int(((direct["M"] >= 0.7) & (direct["freq_mean_hz"] >= 0.5)).sum()),
        "M_only": int(((direct["M"] >= 0.7) & (direct["freq_mean_hz"] < 0.5)).sum()),
        "freq_only": int(((direct["M"] < 0.7) & (direct["freq_mean_hz"] >= 0.5)).sum()),
        "neither": int(((direct["M"] < 0.7) & (direct["freq_mean_hz"] < 0.5)).sum()),
    }
    output["direct_metrics"] = direct_result

    l2 = pd.read_csv(RUN / "processed" / "L2_classified.csv")
    longrun = pd.read_csv(RUN / "processed" / "longrun_classified.csv")
    output["static"] = {
        "L2_shape": list(l2.shape),
        "class_counts": l2["region_class"].value_counts().sort_index().to_dict(),
        "class_summary": l2.groupby("region_class").agg(
            n=("M_mean", "size"),
            M_mean=("M_mean", "mean"),
            within_sd=("M_std", "mean"),
        ).reset_index().to_dict(orient="records"),
        "longrun_n": int(len(longrun)),
        "longrun_fail_total": int((longrun["M_full_55s"] < 0.7).sum()),
        "longrun_fail_working_region": int(
            ((longrun["M_full_55s"] < 0.7) & (longrun["M_short"] >= 0.7)).sum()
        ),
    }

    rest = pd.read_csv(RUN / "processed" / "reachability_from_rest.csv")
    pairs = pd.read_csv(RUN / "processed" / "reachability_pairs.csv")
    pair_summary = []
    for (start, end), group in pairs.groupby(["i_start", "i_end"]):
        eligible = group[group["precondition_pass"] == 1]
        pair_summary.append(
            {
                "i_start": float(start),
                "i_end": float(end),
                "n": int(len(group)),
                "pre_n": int(len(eligible)),
                "success_all": float(group["success"].mean()),
                "success_given_pre": (
                    float(eligible["success"].mean()) if len(eligible) else None
                ),
            }
        )
    output["reachability"] = {
        "from_rest_n": int(len(rest)),
        "from_rest_success_n": int(rest["success"].sum()),
        "from_rest_by_target": rest.groupby("i_end")["success"].agg(["sum", "count", "mean"]).reset_index().to_dict(orient="records"),
        "pair_n": int(len(pairs)),
        "pair_pre_n": int(pairs["precondition_pass"].sum()),
        "pair_success_n": int(pairs["success"].sum()),
        "pair_success_given_pre_n": int(
            pairs.loc[pairs["precondition_pass"] == 1, "success"].sum()
        ),
        "pair_success_given_pre_rate": float(
            pairs.loc[pairs["precondition_pass"] == 1, "success"].mean()
        ),
        "pair_cells": pair_summary,
    }

    delta = pd.read_csv(RUN / "processed" / "hysteresis_deltaM.csv")
    widths = delta.groupby(["hold_ms", "seed"])["abs_delta_M"].mean().unstack("hold_ms")
    holds = sorted(widths.columns.tolist())
    fr_stat, fr_p = friedman_permutation_p(widths[holds].to_numpy(float))
    pairs_h = []
    raw_p = []
    for i, first in enumerate(holds):
        for second in holds[i + 1 :]:
            stat, p_value = wilcoxon_exact_p(widths[first].to_numpy(), widths[second].to_numpy())
            raw_p.append(p_value)
            pairs_h.append(
                {
                    "first_ms": float(first),
                    "second_ms": float(second),
                    "median_diff": float(np.median(widths[second] - widths[first])),
                    "W_plus": stat,
                    "p_raw": p_value,
                }
            )
    for record, adjusted in zip(pairs_h, holm(raw_p)):
        record["p_holm"] = float(adjusted)

    areas = []
    for (hold, seed), group in delta.groupby(["hold_ms", "seed"]):
        group = group.sort_values("i_stim")
        x = group["i_stim"].to_numpy(float)
        signed = group["delta_M"].to_numpy(float)
        areas.append(
            {
                "hold_ms": float(hold),
                "seed": int(seed),
                "signed_area": float(np.trapezoid(signed, x)),
                "absolute_area": float(np.trapezoid(np.abs(signed), x)),
            }
        )
    area_df = pd.DataFrame(areas)
    output["hysteresis"] = {
        "rows": int(len(delta)),
        "width_by_hold": widths.mean().to_dict(),
        "friedman": {"stat": fr_stat, "p_permutation": fr_p},
        "pairwise_wilcoxon": pairs_h,
        "area_by_hold": [
            {
                "hold_ms": float(hold),
                "signed_area_mean": float(group["signed_area"].mean()),
                "signed_area_std": float(group["signed_area"].std()),
                "absolute_area_mean": float(group["absolute_area"].mean()),
                "absolute_area_std": float(group["absolute_area"].std()),
            }
            for hold, group in area_df.groupby("hold_ms")
        ],
    }

    perturb = pd.read_csv(RUN / "processed" / "stability_perturb.csv")
    perturb_rows = []
    for (hold, kick), group in perturb.groupby(["i_hold", "kick_pA"]):
        eligible = group[group["pre_established"] == 1]
        perturb_rows.append(
            {
                "i_hold": float(hold),
                "kick_pA": float(kick),
                "n": int(len(group)),
                "pre_n": int(group["pre_established"].sum()),
                "returned_all_n": int(group["returned"].sum()),
                "returned_without_pre_n": int(
                    ((group["returned"] == 1) & (group["pre_established"] == 0)).sum()
                ),
                "return_given_pre_n": int(eligible["returned"].sum()),
                "return_given_pre_rate": (
                    float(eligible["returned"].mean()) if len(eligible) else None
                ),
            }
        )
    basin = pd.read_csv(RUN / "processed" / "stability_basin.csv")
    onset = pd.read_csv(RUN / "processed" / "stability_onset.csv")
    output["stability"] = {
        "perturb": perturb_rows,
        "basin_shape": list(basin.shape),
        "onset_shape": list(onset.shape),
        "basin_protocols": basin["protocol"].value_counts().to_dict(),
        "onset_protocols": onset["protocol"].value_counts().to_dict(),
        "basin_success_by_I": basin.groupby("i_stim")["in_basin"].mean().to_dict(),
        "onset_success_by_I": onset.groupby("i_stim")["above"].mean().to_dict(),
    }

    print(json.dumps(output, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
