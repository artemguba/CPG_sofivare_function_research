"""01: Recompute locked confirmatory numbers from stored CSVs (no new sims)."""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from experiment.article1_additional.common import (
    CONFIRM_ROOT,
    PRIMARY_M,
    classify_l2_points,
    load_l2,
    load_longrun,
    resolve_run_dir,
    write_json,
)


def _components(points: np.ndarray, eight: bool) -> tuple[int, list[int]]:
    if len(points) == 0:
        return 0, []
    coords = {tuple(np.round(p, 2)) for p in points}
    offs = [(-0.5, 0), (0.5, 0), (0, -0.5), (0, 0.5)]
    if eight:
        offs += [(-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)]
    seen: set[tuple] = set()
    sizes: list[int] = []
    for start in coords:
        if start in seen:
            continue
        q = deque([start])
        seen.add(start)
        size = 0
        while q:
            x, y = q.popleft()
            size += 1
            for dx, dy in offs:
                nb = (round(x + dx, 2), round(y + dy, 2))
                if nb in coords and nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        sizes.append(size)
    return len(sizes), sorted(sizes, reverse=True)


def _recompute_hysteresis() -> list[dict]:
    sham = pd.read_csv(CONFIRM_ROOT / "raw" / "v7_hysteresis" / "sham_control_per_seed.csv")
    rows = []
    for i1, g in sham.groupby("i1"):
        exc = g[g["condition_id"] == "excursion"].set_index("seed")
        sh = g[g["condition_id"] == "sham"].set_index("seed")
        common = exc.index.intersection(sh.index)
        d_exc = exc.loc[common, "delta_M"].astype(float)
        d_sh = sh.loc[common, "delta_M"].astype(float)
        excess = (d_exc - d_sh).to_numpy()
        rows.append(
            {
                "i1": float(i1),
                "n": int(len(common)),
                "mean_delta_exc": float(np.mean(d_exc)),
                "mean_delta_sham": float(np.mean(d_sh)),
                "mean_excess": float(np.mean(excess)),
            }
        )
    return rows


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    l2 = load_l2()
    work = l2[l2["M_mean"] >= PRIMARY_M].copy()
    pts = work[["i_flex", "i_ext"]].to_numpy()
    pca = PCA(n_components=2).fit(pts)
    n4, sz4 = _components(pts, eight=False)
    n8, sz8 = _components(pts, eight=True)
    lr = load_longrun()
    lr_primary = lr.merge(
        work[["i_flex", "i_ext"]],
        on=["i_flex", "i_ext"],
        how="inner",
    )
    trans = pd.read_csv(CONFIRM_ROOT / "raw" / "v7_transitions" / "transition_per_seed.csv")
    inter = pd.read_csv(
        CONFIRM_ROOT / "raw" / "v7_interventions" / "hysteresis_interventions_per_seed.csv"
    )
    recomputed = {
        "source_confirm_run": str(CONFIRM_ROOT),
        "L2_n": int(len(l2)),
        "primary_n_M_ge_070": int(len(work)),
        "center_i_flex": float(work["i_flex"].mean()),
        "center_i_ext": float(work["i_ext"].mean()),
        "pca_explained": [float(x) for x in pca.explained_variance_ratio_],
        "n_components_4neigh": n4,
        "component_sizes_4neigh": sz4,
        "n_components_8neigh": n8,
        "component_sizes_8neigh": sz8,
        "longrun_n_rows": int(len(lr)),
        "longrun_primary_n": int(len(lr_primary)),
        "longrun_primary_pass": float((lr_primary["M_full_55s"] >= PRIMARY_M).mean())
        if len(lr_primary)
        else float("nan"),
        "longrun_primary_fail_n": int((lr_primary["M_full_55s"] < PRIMARY_M).sum())
        if len(lr_primary)
        else 0,
        "transition_n": int(len(trans)),
        "transition_precondition_pass_n": int(trans["precondition_pass"].sum())
        if "precondition_pass" in trans.columns
        else None,
        "transition_success_n": int(trans["success"].sum()) if "success" in trans.columns else None,
        "intervention_n": int(len(inter)),
        "intervention_success_n": int(inter["success"].sum()) if "success" in inter.columns else None,
        "hysteresis_recomputed": _recompute_hysteresis(),
    }
    summary = json_load_summary()
    stored_n = int(summary["primary_region"]["n_points"])
    checks = {
        "L2_n_matches": recomputed["L2_n"] == int(summary["L2_n"]),
        "primary_n_matches": recomputed["primary_n_M_ge_070"] == stored_n,
        "center_i_flex_abs_diff": abs(
            recomputed["center_i_flex"] - float(summary["primary_region"]["center"]["i_flex"])
        ),
        "center_i_ext_abs_diff": abs(
            recomputed["center_i_ext"] - float(summary["primary_region"]["center"]["i_ext"])
        ),
        "transition_zero_success": recomputed["transition_success_n"] == 0,
        "intervention_zero_success": recomputed["intervention_success_n"] == 0,
        "no_current_above_20_in_L2": bool((l2["i_flex"] <= 20).all() and (l2["i_ext"] <= 20).all()),
    }
    classified = classify_l2_points(l2)
    class_counts = classified["region_class"].value_counts().to_dict()
    payload = {
        "recomputed": recomputed,
        "checks": checks,
        "region_class_counts": {k: int(v) for k, v in class_counts.items()},
        "note": "Numbers recomputed from confirmatory CSVs only. No new simulations.",
    }
    write_json(run_dir / "stats" / "01_existing_validation.json", payload)
    classified.to_csv(run_dir / "processed" / "L2_classified.csv", index=False)
    return payload


def json_load_summary() -> dict:
    import json

    return json.loads((CONFIRM_ROOT / "processed" / "v6_narrow_summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    out = main(Path(args.run_dir) if args.run_dir else None)
    print(json_dumps := __import__("json").dumps(out["checks"], indent=2))
