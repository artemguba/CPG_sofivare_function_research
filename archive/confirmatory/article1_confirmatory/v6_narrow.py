"""Narrow 0–20 pA v6 rerun with per-seed rows and refinement lineage."""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiment.v6 import config as v6cfg
from experiment.v6.analysis import analyze_geometry, analyze_topology
from experiment.v6.sim_api import run_simulation

PRIMARY_M_TH = 0.70
TECHNICAL_L0_HOT = 0.50
TECHNICAL_L1_HOT = 0.60
TECHNICAL_L2_CORE = 0.80


def _point_id(level: str, i_flex: float, i_ext: float) -> str:
    return f"{level}:{i_flex:.2f}:{i_ext:.2f}"


def _one_seed(i_flex: float, i_ext: float, seed: int) -> dict[str, Any]:
    result = run_simulation(i_flex, i_ext, seed)
    m = float(result.get("M", np.nan))
    return {
        "i_flex": float(i_flex),
        "i_ext": float(i_ext),
        "seed": int(seed),
        "M": m,
        "valid_trace": bool(np.isfinite(m)),
        "exclusion_reason": "" if np.isfinite(m) else "non_finite_M",
    }


def _run_level(
    points: list[tuple[float, float]],
    n_seeds: int,
    n_jobs: int,
) -> pd.DataFrame:
    jobs = [(i_flex, i_ext, seed) for i_flex, i_ext in points for seed in range(n_seeds)]
    rows = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_one_seed)(i_flex, i_ext, seed) for i_flex, i_ext, seed in jobs
    )
    return pd.DataFrame(rows)


def _aggregate(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (i_flex, i_ext), group in per_seed.groupby(["i_flex", "i_ext"], sort=True):
        m = group.loc[group["valid_trace"], "M"]
        rows.append(
            {
                "i_flex": float(i_flex),
                "i_ext": float(i_ext),
                "M_mean": float(m.mean()) if len(m) else np.nan,
                "M_std": float(m.std(ddof=1)) if len(m) > 1 else 0.0,
                "n_seeds": int(group["seed"].nunique()),
                "n_valid": int(len(m)),
            }
        )
    return pd.DataFrame(rows)


def _stamp_per_seed(
    per_seed: pd.DataFrame,
    level: str,
    run_id: str,
    protocol_id: str,
    parents: dict[tuple[float, float], tuple[str, str]] | None = None,
) -> pd.DataFrame:
    if per_seed.empty:
        return per_seed
    out = per_seed.copy()
    out["run_id"] = run_id
    out["protocol_id"] = protocol_id
    out["level"] = level
    out["point_id"] = [
        _point_id(level, float(r.i_flex), float(r.i_ext)) for r in out.itertuples()
    ]
    if parents is None:
        out["parent_point_id"] = ""
        out["parent_level"] = ""
    else:
        pids = []
        plev = []
        for r in out.itertuples():
            key = (round(float(r.i_flex), 2), round(float(r.i_ext), 2))
            parent_id, parent_level = parents.get(key, ("", ""))
            pids.append(parent_id)
            plev.append(parent_level)
        out["parent_point_id"] = pids
        out["parent_level"] = plev
    return out


def _attach_ids(
    agg: pd.DataFrame,
    level: str,
    parents: dict[tuple[float, float], tuple[str, str]] | None = None,
) -> pd.DataFrame:
    out = agg.copy()
    out["level"] = level
    out["point_id"] = [
        _point_id(level, row.i_flex, row.i_ext) for row in out.itertuples()
    ]
    if parents is None:
        out["parent_point_id"] = ""
        out["parent_level"] = ""
    else:
        parent_ids = []
        parent_levels = []
        for row in out.itertuples():
            key = (round(float(row.i_flex), 2), round(float(row.i_ext), 2))
            parent_id, parent_level = parents.get(key, ("", ""))
            parent_ids.append(parent_id)
            parent_levels.append(parent_level)
        out["parent_point_id"] = parent_ids
        out["parent_level"] = parent_levels
    return out


def _grid_from_centers(
    centers: pd.DataFrame,
    deltas: list[float],
    parent_level: str,
) -> tuple[list[tuple[float, float]], dict[tuple[float, float], tuple[str, str]]]:
    parents: dict[tuple[float, float], tuple[str, str]] = {}
    points: list[tuple[float, float]] = []
    for row in centers.itertuples():
        parent_id = _point_id(parent_level, float(row.i_flex), float(row.i_ext))
        for d_f, d_e in product(deltas, deltas):
            i_f = round(float(row.i_flex) + d_f, 2)
            i_e = round(float(row.i_ext) + d_e, 2)
            if not (v6cfg.I_MIN <= i_f <= v6cfg.I_MAX and v6cfg.I_MIN <= i_e <= v6cfg.I_MAX):
                continue
            key = (i_f, i_e)
            if key not in parents:
                parents[key] = (parent_id, parent_level)
                points.append(key)
            else:
                current = parents[key][0]
                cx, cy = (float(p) for p in current.split(":")[1:])
                if abs(i_f - float(row.i_flex)) + abs(i_e - float(row.i_ext)) < abs(
                    i_f - cx
                ) + abs(i_e - cy):
                    parents[key] = (parent_id, parent_level)
    return sorted(points), parents


def run_narrow_v6(out_dir: Path, run_id: str, n_jobs: int = -1) -> dict[str, Any]:
    v6cfg.configure_v6(i_max=20.0, output_tag="")
    raw = out_dir / "raw" / "v6_dc_0_20"
    processed = out_dir / "processed"
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)

    tracing_pts = [(float(i), float(v6cfg.TRACE_I_EXT_FIXED)) for i in v6cfg.TRACE_I_FLEX]
    tracing_ps = _stamp_per_seed(
        _run_level(tracing_pts, v6cfg.TRACE_N_SEEDS, n_jobs),
        "tracing",
        run_id,
        "v6_tracing_0_20",
    )
    tracing_agg = _attach_ids(_aggregate(tracing_ps), "tracing")

    l0_pts = [(float(f), float(e)) for f, e in product(v6cfg.L0_CURRENTS, v6cfg.L0_CURRENTS)]
    l0_ps = _stamp_per_seed(
        _run_level(l0_pts, v6cfg.L0_N_SEEDS, n_jobs),
        "L0",
        run_id,
        "v6_L0_0_20",
    )
    l0_agg = _attach_ids(_aggregate(l0_ps), "L0")
    l0_hot = l0_agg[l0_agg["M_mean"] >= TECHNICAL_L0_HOT].copy()

    refinement_status = "ok"
    if l0_hot.empty:
        refinement_status = "no_hot_zone"
        l1_ps = pd.DataFrame()
        l2_ps = pd.DataFrame()
        l1_agg = pd.DataFrame()
        l2_agg = pd.DataFrame()
        lineage = pd.DataFrame()
    else:
        l1_pts, l1_parents = _grid_from_centers(l0_hot, v6cfg.L1_DELTA, "L0")
        l1_ps = _stamp_per_seed(
            _run_level(l1_pts, v6cfg.L1_N_SEEDS, n_jobs),
            "L1",
            run_id,
            "v6_L1_0_20",
            l1_parents,
        )
        l1_agg = _attach_ids(_aggregate(l1_ps), "L1", l1_parents)
        l1_hot = l1_agg[l1_agg["M_mean"] >= TECHNICAL_L1_HOT].copy()
        if l1_hot.empty:
            refinement_status = "no_l1_hot_zone"
            l2_ps = pd.DataFrame()
            l2_agg = pd.DataFrame()
        else:
            l2_pts, l2_parents = _grid_from_centers(l1_hot, v6cfg.L2_DELTA, "L1")
            l2_ps = _stamp_per_seed(
                _run_level(l2_pts, v6cfg.L2_N_SEEDS, n_jobs),
                "L2",
                run_id,
                "v6_L2_0_20",
                l2_parents,
            )
            l2_agg = _attach_ids(_aggregate(l2_ps), "L2", l2_parents)
        lineage = pd.concat(
            [
                l0_agg.assign(protocol_id="v6_L0_0_20"),
                l1_agg.assign(protocol_id="v6_L1_0_20"),
                l2_agg.assign(protocol_id="v6_L2_0_20") if not l2_agg.empty else pd.DataFrame(),
            ],
            ignore_index=True,
        )

    tracing_ps.to_csv(raw / "tracing_per_seed.csv", index=False)
    l0_ps.to_csv(raw / "L0_per_seed.csv", index=False)
    (l1_ps if not l1_ps.empty else pd.DataFrame()).to_csv(raw / "L1_per_seed.csv", index=False)
    (l2_ps if not l2_ps.empty else pd.DataFrame()).to_csv(raw / "L2_per_seed.csv", index=False)
    tracing_agg.to_csv(processed / "tracing_data.csv", index=False)
    l0_agg.to_csv(processed / "L0_data.csv", index=False)
    (l1_agg if not l1_agg.empty else pd.DataFrame()).to_csv(processed / "L1_data.csv", index=False)
    (l2_agg if not l2_agg.empty else pd.DataFrame()).to_csv(processed / "L2_data.csv", index=False)
    if not lineage.empty:
        lineage.to_csv(processed / "refinement_lineage.csv", index=False)

    if not l2_agg.empty:
        l2_ge = l2_agg.copy()
        # Existing helper uses M_mean > thr; TZ primary rule is M >= 0.70.
        l2_ge["M_mean"] = l2_ge["M_mean"] - 1e-15
        geometry = analyze_geometry(l2_ge, PRIMARY_M_TH)
        topology = analyze_topology(l2_ge, PRIMARY_M_TH)
        geometry["n_points_ge"] = int((l2_agg["M_mean"] >= PRIMARY_M_TH).sum())
        geometry["topology"] = topology
    else:
        geometry = {"n_points": 0}
    summary = {
        "run_id": run_id,
        "refinement_status": refinement_status,
        "primary_M_threshold": PRIMARY_M_TH,
        "technical_thresholds": {
            "L0_hot": TECHNICAL_L0_HOT,
            "L1_hot": TECHNICAL_L1_HOT,
            "L2_core": TECHNICAL_L2_CORE,
        },
        "tracing_n_i_flex": int(tracing_agg["i_flex"].nunique()) if not tracing_agg.empty else 0,
        "L0_n": int(len(l0_agg)),
        "L0_hot_n": int(len(l0_hot)),
        "L1_n": int(len(l1_agg)) if not l1_agg.empty else 0,
        "L2_n": int(len(l2_agg)) if not l2_agg.empty else 0,
        "primary_region": geometry,
    }
    (processed / "v6_narrow_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (processed / "threshold_definition.json").write_text(
        json.dumps(
            {
                "primary_M_threshold": PRIMARY_M_TH,
                "rule": "M >= M_th",
                "technical_refinement_separated": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary
