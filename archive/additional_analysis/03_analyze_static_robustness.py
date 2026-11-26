"""03: Center vs boundary robustness from L2, long-run, and direct-metric rows."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from experiment.article1_additional.common import (
    PRIMARY_M,
    bootstrap_ci,
    classify_l2_points,
    holm,
    load_l2,
    load_longrun,
    resolve_run_dir,
    write_json,
)


def _mw(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    b = np.asarray(b, dtype=float)
    b = b[np.isfinite(b)]
    if a.size < 3 or b.size < 3:
        return {"n_a": int(a.size), "n_b": int(b.size), "u": float("nan"), "p": float("nan")}
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return {"n_a": int(a.size), "n_b": int(b.size), "u": float(u), "p": float(p)}


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    l2 = classify_l2_points(load_l2())
    lr = load_longrun()
    lr = lr.merge(
        l2[["i_flex", "i_ext", "region_class", "dist_to_center", "M_mean", "M_std"]],
        on=["i_flex", "i_ext"],
        how="left",
    )
    direct_path = run_dir / "processed" / "direct_metrics_per_seed.csv"
    direct = pd.read_csv(direct_path) if direct_path.exists() else pd.DataFrame()

    class_order = ["center", "interior", "boundary", "near_boundary", "exterior"]
    l2_rows = []
    for cls in class_order:
        sub = l2[l2["region_class"] == cls]
        l2_rows.append(
            {
                "region_class": cls,
                "n_points": int(len(sub)),
                "M_mean": float(sub["M_mean"].mean()) if len(sub) else float("nan"),
                "M_std_of_means": float(sub["M_mean"].std()) if len(sub) else float("nan"),
                "mean_within_point_std": float(sub["M_std"].mean()) if len(sub) else float("nan"),
                "mean_dist_to_center": float(sub["dist_to_center"].mean()) if len(sub) else float("nan"),
            }
        )
    pd.DataFrame(l2_rows).to_csv(run_dir / "processed" / "03_l2_by_class.csv", index=False)

    lr_rows = []
    for cls in class_order:
        sub = lr[lr["region_class"] == cls]
        if not len(sub):
            continue
        mfull = sub["M_full_55s"].to_numpy()
        lo, hi = bootstrap_ci(mfull)
        lr_rows.append(
            {
                "region_class": cls,
                "n_rows": int(len(sub)),
                "n_points": int(sub.groupby(["i_flex", "i_ext"]).ngroups),
                "M_full_mean": float(np.nanmean(mfull)),
                "M_full_ci_low": lo,
                "M_full_ci_high": hi,
                "pass_rate_Mfull_ge_070": float(np.mean(mfull >= PRIMARY_M)),
                "frac_above_mean": float(sub["frac_above_threshold"].mean()),
                "M_sliding_std_mean": float(sub["M_sliding_std"].mean()),
            }
        )
    pd.DataFrame(lr_rows).to_csv(run_dir / "processed" / "03_longrun_by_class.csv", index=False)

    comparisons = []
    pairs = [("center", "boundary"), ("center", "near_boundary"), ("interior", "boundary")]
    for a, b in pairs:
        la = l2[l2["region_class"] == a]["M_mean"]
        lb = l2[l2["region_class"] == b]["M_mean"]
        comparisons.append({"source": "L2_M_mean", "a": a, "b": b, **_mw(la, lb)})
        sa = l2[l2["region_class"] == a]["M_std"]
        sb = l2[l2["region_class"] == b]["M_std"]
        comparisons.append({"source": "L2_M_std", "a": a, "b": b, **_mw(sa, sb)})
        if len(lr):
            comparisons.append(
                {
                    "source": "longrun_M_full",
                    "a": a,
                    "b": b,
                    **_mw(
                        lr[lr["region_class"] == a]["M_full_55s"],
                        lr[lr["region_class"] == b]["M_full_55s"],
                    ),
                }
            )
    pvals = [c["p"] for c in comparisons]
    for c, adj in zip(comparisons, holm(pvals)):
        c["p_holm"] = adj

    fail = lr[lr["M_full_55s"] < PRIMARY_M].copy()
    fail_summary = {
        "n_fail": int(len(fail)),
        "points": fail.groupby(["i_flex", "i_ext", "region_class"])
        .size()
        .reset_index(name="n_seeds")
        .to_dict(orient="records")
        if len(fail)
        else [],
    }

    direct_stats = {}
    if len(direct):
        drows = []
        for cls, g in direct.groupby("region_class"):
            drows.append(
                {
                    "region_class": cls,
                    "n": int(len(g)),
                    "M_mean": float(g["M"].mean()),
                    "freq_mean": float(g["freq_mean_hz"].mean()),
                    "cv_isi_mean": float(g["cv_isi_mean"].mean()),
                    "plv_cpg_mean": float(g["plv_cpg"].mean()),
                }
            )
        pd.DataFrame(drows).to_csv(run_dir / "processed" / "03_direct_by_class.csv", index=False)
        direct_stats = {"n_rows": int(len(direct)), "classes": drows}

    payload = {
        "l2_by_class": l2_rows,
        "longrun_by_class": lr_rows,
        "pairwise_tests": comparisons,
        "longrun_failures": fail_summary,
        "direct_metrics": direct_stats,
        "interpretation_guard": (
            "Boundary points can have high short-window M and still fail long-run "
            "stability. Do not equate M>=0.70 with a uniformly robust working region."
        ),
    }
    write_json(run_dir / "stats" / "03_static_robustness.json", payload)
    l2.to_csv(run_dir / "processed" / "L2_classified.csv", index=False)
    lr.to_csv(run_dir / "processed" / "longrun_classified.csv", index=False)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None))
