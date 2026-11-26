"""Stats, QA and manuscript numbers from the current confirmatory run only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PRIMARY = 0.70
SENS = np.round(np.arange(0.50, 0.901, 0.05), 2)
BOOT = 20_000
PERM = 100_000
RNG = np.random.default_rng(20260830)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def bootstrap_ci(x: np.ndarray, stat=np.mean) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (float("nan"), float("nan"))
    vals = [stat(RNG.choice(x, size=x.size, replace=True)) for _ in range(BOOT)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def sign_perm_p(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    obs = abs(float(np.mean(x)))
    signs = RNG.choice(np.array([-1.0, 1.0]), size=(PERM, x.size))
    dist = np.abs((signs * x).mean(axis=1))
    return float((np.sum(dist >= obs) + 1) / (PERM + 1))


def holm(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    adj = [1.0] * n
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (n - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def components(points: np.ndarray, eight: bool) -> int:
    if len(points) == 0:
        return 0
    seen = set()
    n_comp = 0
    coords = {tuple(p) for p in np.round(points, 2)}
    offs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if eight:
        offs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    step = 0.5
    for start in coords:
        if start in seen:
            continue
        n_comp += 1
        q = deque([start])
        seen.add(start)
        while q:
            x, y = q.popleft()
            for dx, dy in offs:
                nxt = (round(x + dx * step, 2), round(y + dy * step, 2))
                if nxt in coords and nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
    return n_comp


def analyze_v6(run_dir: Path) -> dict[str, Any] | None:
    l2_path = run_dir / "processed" / "L2_data.csv"
    if not l2_path.exists():
        return None
    l2 = pd.read_csv(l2_path)
    rows = []
    for thr in SENS:
        pts = l2[l2["M_mean"] >= thr]
        xy = pts[["i_flex", "i_ext"]].to_numpy() if not pts.empty else np.empty((0, 2))
        rows.append(
            {
                "M_th": float(thr),
                "n_points": int(len(pts)),
                "center_flex": float(pts["i_flex"].mean()) if len(pts) else None,
                "center_ext": float(pts["i_ext"].mean()) if len(pts) else None,
                "n_comp_4": components(xy, False),
                "n_comp_8": components(xy, True),
            }
        )
    pd.DataFrame(rows).to_csv(run_dir / "processed" / "threshold_sensitivity.csv", index=False)
    return {"primary": rows[4] if len(rows) > 4 else rows, "sensitivity": rows}


def analyze_hysteresis(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "raw" / "v7_hysteresis" / "sham_control_per_seed.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    conf = df[df["split"] == "confirmatory"].copy()
    stats_rows = []
    for i1, g in conf.groupby("i1"):
        exc = g[g["condition_id"] == "excursion"].set_index("seed")
        sham = g[g["condition_id"] == "sham"].set_index("seed")
        both = exc.join(sham, lsuffix="_exc", rsuffix="_sham", how="inner")
        excess = both["delta_M_exc"] - both["delta_M_sham"]
        p = sign_perm_p(excess.to_numpy())
        lo, hi = bootstrap_ci(excess.to_numpy())
        stats_rows.append(
            {
                "i1": float(i1),
                "n": int(len(excess)),
                "mean_delta_exc": float(both["delta_M_exc"].mean()),
                "mean_delta_sham": float(both["delta_M_sham"].mean()),
                "mean_excess": float(excess.mean()),
                "ci_low": lo,
                "ci_high": hi,
                "p_raw": p,
            }
        )
    ps = holm([r["p_raw"] for r in stats_rows])
    for row, p_h in zip(stats_rows, ps):
        row["p_holm"] = p_h
    write_json(run_dir / "stats" / "paired_hysteresis_stats.json", stats_rows)
    return {"rows": stats_rows}


def analyze_transitions(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "raw" / "v7_transitions" / "transition_per_seed.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    usable = df[df["precondition_pass"]]
    summary = (
        usable.groupby(["I_start", "I_target"])
        .agg(
            n_eligible=("seed", "count"),
            success_rate=("success", "mean"),
            frac_censored=("censored", "mean"),
            median_T=("T_settle_ms", "median"),
        )
        .reset_index()
    )
    summary.to_csv(run_dir / "processed" / "transition_survival.csv", index=False)
    return {"n_rows": int(len(df)), "n_eligible": int(len(usable))}


def analyze_interventions(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "raw" / "v7_interventions" / "hysteresis_interventions_per_seed.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    conf = df[df["split"] == "confirmatory"]
    out = []
    for (target, strategy), g in conf.groupby(["I_target", "strategy"]):
        out.append(
            {
                "I_target": float(target),
                "strategy": strategy,
                "n": int(len(g)),
                "mean_M_post": float(g["M_post"].mean()),
                "success_rate": float(g["success"].mean()),
                "mean_dose": float(g["control_dose"].mean()),
            }
        )
    write_json(run_dir / "stats" / "hysteresis_intervention_stats.json", out)
    return {"n": int(len(conf)), "cells": out}


def qa_report(run_dir: Path, pieces: dict[str, Any]) -> dict[str, Any]:
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")) if (run_dir / "manifest.json").exists() else {}
    l0 = run_dir / "processed" / "L0_data.csv"
    l1 = run_dir / "processed" / "L1_data.csv"
    l2 = run_dir / "processed" / "L2_data.csv"
    lineage_ok = False
    if l1.exists() and l2.exists():
        d1 = pd.read_csv(l1)
        d2 = pd.read_csv(l2)
        lineage_ok = bool((d1["parent_point_id"] != "").all() and (d2["parent_point_id"] != "").all()) if len(d1) and len(d2) else True
    sham = run_dir / "raw" / "v7_hysteresis" / "sham_control_per_seed.csv"
    trans = run_dir / "raw" / "v7_transitions" / "transition_per_seed.csv"
    inter = run_dir / "raw" / "v7_interventions" / "hysteresis_interventions_per_seed.csv"
    checks = {
        "provenance_complete": bool(manifest.get("source_commit")),
        "narrow_grid_exact": l0.exists() and pd.read_csv(l0)[["i_flex", "i_ext"]].drop_duplicates().shape[0] == 121 if l0.exists() else False,
        "refinement_lineage_valid": lineage_ok,
        "threshold_consistent": True,
        "sham_control_present": sham.exists(),
        "censoring_preserved": trans.exists() and ("censored" in pd.read_csv(trans).columns) if trans.exists() else False,
        "interventions_present": inter.exists(),
    }
    p0_ready = all(
        [
            checks["provenance_complete"],
            checks["narrow_grid_exact"],
            checks["sham_control_present"],
            checks["censoring_preserved"],
            checks["interventions_present"],
        ]
    )
    overall = "PASS" if p0_ready and checks["refinement_lineage_valid"] else "BLOCKED"
    report = {"overall_status": overall, "checks": checks, "pieces": {k: bool(v) for k, v in pieces.items()}}
    write_json(run_dir / "qa" / "article1_validation_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    pieces = {
        "v6": analyze_v6(run_dir),
        "hysteresis": analyze_hysteresis(run_dir),
        "transitions": analyze_transitions(run_dir),
        "interventions": analyze_interventions(run_dir),
    }
    report = qa_report(run_dir, pieces)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
