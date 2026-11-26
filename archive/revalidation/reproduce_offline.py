from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


RUN_ID = "20260830_183906_nogit"
PRIMARY_THRESHOLD = 0.70
SENSITIVITY_THRESHOLDS = np.round(np.arange(0.50, 0.901, 0.05), 2)
BOOTSTRAP_REPS = 20_000
PERMUTATION_REPS = 100_000
RNG_SEED = 20260830
CORE_TRANSITION_LEVELS = (10.0, 12.0, 14.0, 16.0, 19.0)

RUN_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = RUN_DIR.parents[1]
RAW_DIR = RUN_DIR / "raw"
PROCESSED_DIR = RUN_DIR / "processed"
FIGURES_DIR = RUN_DIR / "figures"
STATS_DIR = RUN_DIR / "stats"
PATCH_DIR = RUN_DIR / "manuscript_patch"
QA_DIR = RUN_DIR / "qa"


INPUTS: dict[str, Path] = {
    "source_manuscript.md": PROJECT_ROOT / "Три_раздела_Результаты_для_статей.md",
    "technical_spec.docx": PROJECT_ROOT / "ТЗ_для_нейросети_исправление_редакторских_проверок_статья_1.docx",
    "v6_tracing.csv": PROJECT_ROOT / "output" / "v6" / "data" / "tracing_data.csv",
    "v6_L0.csv": PROJECT_ROOT / "output" / "v6" / "data" / "L0_data.csv",
    "v6_L1.csv": PROJECT_ROOT / "output" / "v6" / "data" / "L1_data.csv",
    "v6_L2.csv": PROJECT_ROOT / "output" / "v6" / "data" / "L2_data.csv",
    "v6_grid.json": PROJECT_ROOT / "output" / "v6" / "config" / "grid.json",
    "v6_threshold.json": PROJECT_ROOT / "output" / "v6" / "data" / "M_threshold.json",
    "v6_analysis_source.json": PROJECT_ROOT / "output" / "v6" / "data" / "analysis.json",
    "v6_long_summary.csv": PROJECT_ROOT
    / "output"
    / "v6"
    / "long_run"
    / "data"
    / "long_run_summary.csv",
    "v6_long_sliding.csv": PROJECT_ROOT
    / "output"
    / "v6"
    / "long_run"
    / "data"
    / "long_run_sliding_M.csv",
    "v6_long_meta.json": PROJECT_ROOT
    / "output"
    / "v6"
    / "long_run"
    / "data"
    / "long_run_meta.json",
    "v6_wide_L0.csv": PROJECT_ROOT / "output" / "v6_1600pA" / "data" / "L0_data.csv",
    "v6_wide_L1.csv": PROJECT_ROOT / "output" / "v6_1600pA" / "data" / "L1_data.csv",
    "v6_wide_L2.csv": PROJECT_ROOT / "output" / "v6_1600pA" / "data" / "L2_data.csv",
    "v6_wide_grid.json": PROJECT_ROOT / "output" / "v6_1600pA" / "config" / "grid.json",
    "v6_wide_threshold.json": PROJECT_ROOT
    / "output"
    / "v6_1600pA"
    / "data"
    / "M_threshold.json",
    "v5_tracing.csv": PROJECT_ROOT / "output" / "v5" / "data" / "tracing_data.csv",
    "v5_L0.csv": PROJECT_ROOT / "output" / "v5" / "data" / "L0_data.csv",
    "v7_per_seed.csv": PROJECT_ROOT
    / "output"
    / "v7_transients"
    / "data"
    / "per_seed_metrics.csv",
    "v7_dense_raw.csv": PROJECT_ROOT
    / "output"
    / "v7_transients"
    / "data"
    / "fig3_hysteresis_dense_raw.csv",
    "v7_transition_raw.csv": PROJECT_ROOT
    / "output"
    / "v7_transients"
    / "data"
    / "fig4_transitions_raw.csv",
    "model.joblib": PROJECT_ROOT / "output" / "models" / "histgb_dc_labeled.joblib",
    "model_metrics.json": PROJECT_ROOT / "output" / "models" / "histgb_dc_train_metrics.json",
    "model_report.md": PROJECT_ROOT / "output" / "models" / "histgb_dc_train_report.md",
    "labeling_manifest.csv": PROJECT_ROOT / "output" / "data" / "labeling_manifest_dc.csv",
}


def ensure_dirs() -> None:
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        FIGURES_DIR,
        STATS_DIR,
        PATCH_DIR,
        QA_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def finite_or_none(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_or_none(item) for item in value]
    return value


def copy_inputs(refresh: bool) -> dict[str, dict[str, Any]]:
    inventory: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for target_name, source in INPUTS.items():
        if not source.is_file():
            missing.append(str(source))
            continue
        target = RAW_DIR / target_name
        if refresh or not target.exists():
            shutil.copy2(source, target)
        inventory[target_name] = {
            "source_path": str(source),
            "copied_path": str(target.relative_to(RUN_DIR)),
            "size_bytes": target.stat().st_size,
            "sha256": sha256_file(target),
        }
    inventory["_missing"] = {"paths": missing}
    write_json(QA_DIR / "input_inventory.json", inventory)
    return inventory


def source_commit() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return commit, bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None


def tree_snapshot() -> dict[str, Any]:
    roots = [
        PROJECT_ROOT / "experiment",
        PROJECT_ROOT / "SpikingNN" / "src",
        PROJECT_ROOT / "portable_mode_pipeline_bundle",
    ]
    files: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        files.extend(path for path in root.rglob("*.py") if path.is_file())
    for extra in (
        PROJECT_ROOT / "portable_mode_pipeline_bundle" / "requirements.txt",
        PROJECT_ROOT / "experiment" / "config.py",
    ):
        if extra.is_file():
            files.append(extra)
    files = sorted(set(files), key=lambda path: path.relative_to(PROJECT_ROOT).as_posix())

    combined = hashlib.sha256()
    entries: list[dict[str, Any]] = []
    for path in files:
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        digest = sha256_file(path)
        combined.update(relative.encode("utf-8"))
        combined.update(b"\0")
        combined.update(digest.encode("ascii"))
        combined.update(b"\n")
        entries.append({"path": relative, "sha256": digest, "size_bytes": path.stat().st_size})
    write_json(QA_DIR / "code_snapshot_files.json", entries)
    return {
        "algorithm": "sha256(relative_path + NUL + file_sha256 + LF), sorted by path",
        "n_files": len(entries),
        "snapshot_sha256": combined.hexdigest(),
        "file_index": str((QA_DIR / "code_snapshot_files.json").relative_to(RUN_DIR)),
    }


def environment_lock() -> list[str]:
    rows = sorted(
        f"{dist.metadata.get('Name', 'unknown')}=={dist.version}"
        for dist in importlib.metadata.distributions()
    )
    (RUN_DIR / "environment_lock.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return rows


def feature_schema_hash() -> tuple[list[str], str]:
    names = [
        "plv_clip",
        "amp",
        "phase_hilbert",
        "phase_peaks180",
        "corr_anti",
        "peakcount_sim",
        "env_peaks_flex",
        "env_peaks_ext",
    ]
    digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    return names, digest


def smoke_test() -> dict[str, Any]:
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(PROJECT_ROOT / "SpikingNN" / "src"))
    try:
        from experiment.v7.metrics_transient import sliding_m_dyn
        from experiment.v7.sim_api import run_step_levels

        result = run_step_levels(
            levels=[(0.0, 14.0)],
            seed=99173,
            duration_ms=1500.0,
            noise_percent=0.05,
            record_cpg_v=False,
        )
        sliding = sliding_m_dyn(
            result["t_ms"],
            result["F_flex"],
            result["F_ext"],
            window_ms=1000.0,
            step_ms=50.0,
            threshold=PRIMARY_THRESHOLD,
        )
        required = {"t_ms", "I_stim", "F_flex", "F_ext", "seed", "levels", "duration_ms"}
        missing = sorted(required - set(result))
        finite_scores = np.asarray(sliding["M_dyn"], dtype=float)
        finite_scores = finite_scores[np.isfinite(finite_scores)]
        payload = {
            "status": "PASS" if not missing and finite_scores.size else "FAIL",
            "purpose": "schema/model smoke test only; not a confirmatory result",
            "seed": 99173,
            "duration_ms": 1500.0,
            "n_native_samples": len(result["t_ms"]),
            "required_keys_missing": missing,
            "n_m_dyn_windows": len(sliding["M_dyn"]),
            "n_finite_m_dyn_windows": int(finite_scores.size),
            "m_dyn_min": finite_or_none(np.min(finite_scores) if finite_scores.size else np.nan),
            "m_dyn_max": finite_or_none(np.max(finite_scores) if finite_scores.size else np.nan),
        }
    except Exception as exc:  # pragma: no cover - recorded diagnostic path
        payload = {
            "status": "FAIL",
            "purpose": "schema/model smoke test only; not a confirmatory result",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    write_json(QA_DIR / "smoke_test.json", payload)
    return payload


def connected_components(points: np.ndarray, diagonal: bool) -> list[int]:
    if len(points) == 0:
        return []
    coords = {(round(float(x), 6), round(float(y), 6)) for x, y in points}
    if diagonal:
        offsets = [
            (dx, dy)
            for dx in (-0.5, 0.0, 0.5)
            for dy in (-0.5, 0.0, 0.5)
            if not (dx == 0.0 and dy == 0.0)
        ]
    else:
        offsets = [(-0.5, 0.0), (0.5, 0.0), (0.0, -0.5), (0.0, 0.5)]
    unseen = set(coords)
    sizes: list[int] = []
    while unseen:
        start = unseen.pop()
        queue: deque[tuple[float, float]] = deque([start])
        size = 0
        while queue:
            x, y = queue.popleft()
            size += 1
            for dx, dy in offsets:
                neighbour = (round(x + dx, 6), round(y + dy, 6))
                if neighbour in unseen:
                    unseen.remove(neighbour)
                    queue.append(neighbour)
        sizes.append(size)
    return sorted(sizes, reverse=True)


def pca_summary(points: np.ndarray) -> tuple[float | None, float | None, float | None, float | None]:
    if len(points) < 3:
        return None, None, None, None
    center = points.mean(axis=0)
    _, singular_values, _ = np.linalg.svd(points - center, full_matrices=False)
    variances = singular_values**2 / max(1, len(points) - 1)
    ratios = variances / variances.sum()
    return float(center[0]), float(center[1]), float(ratios[0]), float(ratios[1])


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    reps: int = BOOTSTRAP_REPS,
    seed_offset: int = 0,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan")
    rng = np.random.default_rng(RNG_SEED + seed_offset)
    estimates = np.empty(reps, dtype=float)
    batch = 1000
    for start in range(0, reps, batch):
        count = min(batch, reps - start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        samples = values[indices]
        if statistic is np.mean:
            estimates[start : start + count] = samples.mean(axis=1)
        elif statistic is np.median:
            estimates[start : start + count] = np.median(samples, axis=1)
        else:
            estimates[start : start + count] = [statistic(sample) for sample in samples]
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def sign_permutation_p(
    values: np.ndarray,
    reps: int = PERMUTATION_REPS,
    seed_offset: int = 0,
) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(RNG_SEED + 10_000 + seed_offset)
    exceed = 0
    batch = 2500
    for start in range(0, reps, batch):
        count = min(batch, reps - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(count, len(values)))
        permuted = np.abs((signs * values).mean(axis=1))
        exceed += int(np.count_nonzero(permuted >= observed - 1e-15))
    return float((exceed + 1) / (reps + 1))


def holm_adjust(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return adjusted.tolist()
    order = valid[np.argsort(values[valid])]
    running = 0.0
    m = len(order)
    for rank, index in enumerate(order):
        candidate = min(1.0, (m - rank) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def analyze_v6(dense_branch: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    tracing = pd.read_csv(RAW_DIR / "v6_tracing.csv")
    l0 = pd.read_csv(RAW_DIR / "v6_L0.csv")
    l1 = pd.read_csv(RAW_DIR / "v6_L1.csv")
    l2 = pd.read_csv(RAW_DIR / "v6_L2.csv")
    long_summary = pd.read_csv(RAW_DIR / "v6_long_summary.csv")

    branch_means = (
        dense_branch[dense_branch["I"] <= 70.0]
        .groupby(["branch", "I"], as_index=False)["M_ss"]
        .mean()
        .pivot(index="I", columns="branch", values="M_ss")
        .dropna(subset=["up", "down"])
    )

    sensitivity_rows: list[dict[str, Any]] = []
    long_keys = {
        (round(float(row.i_flex), 6), round(float(row.i_ext), 6))
        for row in long_summary.itertuples()
    }
    for threshold in SENSITIVITY_THRESHOLDS:
        selected = l2[l2["M_mean"] >= threshold].copy()
        points = selected[["i_flex", "i_ext"]].drop_duplicates().to_numpy(float)
        comp4 = connected_components(points, diagonal=False)
        comp8 = connected_components(points, diagonal=True)
        center_x, center_y, pca1, pca2 = pca_summary(points)
        selected_keys = {
            (round(float(row.i_flex), 6), round(float(row.i_ext), 6))
            for row in selected.itertuples()
        }
        matched_keys = selected_keys & long_keys
        matched = long_summary[
            long_summary.apply(
                lambda row: (round(float(row["i_flex"]), 6), round(float(row["i_ext"]), 6))
                in matched_keys,
                axis=1,
            )
        ]
        crossing = (
            ((branch_means["up"] >= threshold) & (branch_means["down"] < threshold))
            | ((branch_means["down"] >= threshold) & (branch_means["up"] < threshold))
        )
        sensitivity_rows.append(
            {
                "M_threshold": threshold,
                "n_points": len(points),
                "grid_cell_area_proxy_pA2": len(points) * 0.25,
                "center_i_flex_pA": center_x,
                "center_i_ext_pA": center_y,
                "pca_variance_1": pca1,
                "pca_variance_2": pca2,
                "components_4": len(comp4),
                "largest_component_4": comp4[0] if comp4 else 0,
                "components_8": len(comp8),
                "largest_component_8": comp8[0] if comp8 else 0,
                "long_run_coverage_n": len(matched),
                "long_run_coverage_fraction": len(matched) / len(points) if len(points) else np.nan,
                "long_run_pass_n": int((matched["M_full_55s"] >= threshold).sum()),
                "long_run_pass_fraction_observed": (
                    float((matched["M_full_55s"] >= threshold).mean()) if len(matched) else np.nan
                ),
                "branch_crossing_levels_0_70_n": int(crossing.sum()),
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(PROCESSED_DIR / "threshold_sensitivity.csv", index=False)

    primary = sensitivity[np.isclose(sensitivity["M_threshold"], PRIMARY_THRESHOLD)].iloc[0]
    primary_points = l2[l2["M_mean"] >= PRIMARY_THRESHOLD][["i_flex", "i_ext"]].to_numpy(float)
    comp4_primary = connected_components(primary_points, diagonal=False)
    comp8_primary = connected_components(primary_points, diagonal=True)
    trace_values = np.sort(tracing["i_flex"].unique())
    trace_step = np.diff(trace_values)

    wide_l0 = pd.read_csv(RAW_DIR / "v6_wide_L0.csv")
    wide_l1 = pd.read_csv(RAW_DIR / "v6_wide_L1.csv")
    wide_l2 = pd.read_csv(RAW_DIR / "v6_wide_L2.csv")
    wide_threshold_raw = json.loads((RAW_DIR / "v6_wide_threshold.json").read_text(encoding="utf-8"))
    if isinstance(wide_threshold_raw, dict):
        wide_threshold = float(
            wide_threshold_raw.get("M_threshold", wide_threshold_raw.get("threshold", 0.5))
        )
    else:
        wide_threshold = float(wide_threshold_raw)

    v5_l1_exists = (PROJECT_ROOT / "output" / "v5" / "data" / "L1_data.csv").exists()
    v5_l2_exists = (PROJECT_ROOT / "output" / "v5" / "data" / "L2_data.csv").exists()

    outlier = long_summary.loc[long_summary["M_full_55s"].idxmin()]
    summary = {
        "source_type": "preserved aggregate outputs; no v6 per-seed CSV or original run_id",
        "primary_threshold": PRIMARY_THRESHOLD,
        "grid_checks": {
            "tracing_unique_i_flex": int(len(trace_values)),
            "tracing_min_i_flex": float(trace_values.min()),
            "tracing_max_i_flex": float(trace_values.max()),
            "tracing_step_exact_0_4": bool(
                len(trace_step) == 50 and np.allclose(trace_step, 0.4)
            ),
            "tracing_fixed_i_ext": sorted(tracing["i_ext"].unique().astype(float).tolist()),
            "tracing_per_seed_available": False,
            "L0_rows": int(len(l0)),
            "L0_unique_pairs": int(l0[["i_flex", "i_ext"]].drop_duplicates().shape[0]),
            "L1_rows": int(len(l1)),
            "L2_rows": int(len(l2)),
            "lineage_fields_available": False,
        },
        "primary_region": {
            "n_points": int(primary["n_points"]),
            "center_i_flex_pA": float(primary["center_i_flex_pA"]),
            "center_i_ext_pA": float(primary["center_i_ext_pA"]),
            "pca_variance": [
                float(primary["pca_variance_1"]),
                float(primary["pca_variance_2"]),
            ],
            "component_sizes_4": comp4_primary,
            "component_sizes_8": comp8_primary,
            "grid_cell_area_proxy_pA2": float(primary["grid_cell_area_proxy_pA2"]),
        },
        "long_run": {
            "n_points": int(len(long_summary)),
            "seed_values": sorted(long_summary["seed"].unique().astype(int).tolist()),
            "mean_M_full_55s": float(long_summary["M_full_55s"].mean()),
            "pass_n_at_0_70": int((long_summary["M_full_55s"] >= PRIMARY_THRESHOLD).sum()),
            "pass_fraction_at_0_70": float(
                (long_summary["M_full_55s"] >= PRIMARY_THRESHOLD).mean()
            ),
            "mean_fraction_windows_above_0_70": float(
                long_summary["frac_above_threshold"].mean()
            ),
            "all_windows_pass_n": int(
                np.isclose(long_summary["frac_above_threshold"], 1.0).sum()
            ),
            "mean_sliding_std": float(long_summary["M_sliding_std"].mean()),
            "mean_trend": float(long_summary["M_trend"].mean()),
            "minimum_point": {
                "i_flex": float(outlier["i_flex"]),
                "i_ext": float(outlier["i_ext"]),
                "M_short": float(outlier["M_short"]),
                "M_full_55s": float(outlier["M_full_55s"]),
            },
        },
        "wide_scan_audit": {
            "threshold": wide_threshold,
            "L0_rows": int(len(wide_l0)),
            "L0_hot_n": int((wide_l0["M_mean"] >= wide_threshold).sum()),
            "L1_rows": int(len(wide_l1)),
            "L2_rows": int(len(wide_l2)),
            "violates_no_hot_zone_rule": bool(
                (wide_l0["M_mean"] >= wide_threshold).sum() == 0
                and (len(wide_l1) > 0 or len(wide_l2) > 0)
            ),
            "use_for_article1_primary_claims": False,
        },
        "v5_status": {
            "protocol": "pulse amplitude × period, not the v6 DC current-pair protocol",
            "baseline_L1_exists": v5_l1_exists,
            "baseline_L2_exists": v5_l2_exists,
            "evidence_policy": "excluded from all primary article-1 claims",
        },
    }
    write_json(PROCESSED_DIR / "v6_recalculated_summary.json", finite_or_none(summary))
    return summary, sensitivity


def analyze_v7_paired() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    per_seed = pd.read_csv(RAW_DIR / "v7_per_seed.csv")
    per_seed["delta_M_signed"] = per_seed["phase3_M_ss"] - per_seed["phase1_M_ss"]
    per_seed["H_abs_recalculated"] = per_seed["delta_M_signed"].abs()
    per_seed["delta_frequency_signed_hz"] = (
        per_seed["phase3_freq_hz"] - per_seed["phase1_freq_hz"]
    )
    per_seed["phase1_pass_0_70"] = per_seed["phase1_M_ss"] >= PRIMARY_THRESHOLD
    per_seed["phase3_pass_0_70"] = per_seed["phase3_M_ss"] >= PRIMARY_THRESHOLD
    per_seed.to_csv(PROCESSED_DIR / "v7_paired_per_seed.csv", index=False)

    rows: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for index, (scenario, group) in enumerate(per_seed.groupby("scenario", sort=False)):
        delta = group["delta_M_signed"].to_numpy(float)
        mean_ci = bootstrap_ci(delta, np.mean, seed_offset=100 + index)
        median_ci = bootstrap_ci(delta, np.median, seed_offset=200 + index)
        p_perm = sign_permutation_p(delta, seed_offset=300 + index)
        try:
            wilcoxon = stats.wilcoxon(delta, alternative="two-sided", zero_method="wilcox")
            p_wilcoxon = float(wilcoxon.pvalue)
        except ValueError:
            p_wilcoxon = 1.0
        raw_p.append(p_perm)
        rows.append(
            {
                "scenario": scenario,
                "I1_pA": float(group["i1"].iloc[0]),
                "I_high_pA": float(group["i2"].iloc[0]),
                "n_seed": int(group["seed"].nunique()),
                "phase1_M_mean": float(group["phase1_M_ss"].mean()),
                "phase1_M_sd": float(group["phase1_M_ss"].std(ddof=1)),
                "phase3_M_mean": float(group["phase3_M_ss"].mean()),
                "phase3_M_sd": float(group["phase3_M_ss"].std(ddof=1)),
                "delta_M_signed_mean": float(delta.mean()),
                "delta_M_signed_median": float(np.median(delta)),
                "delta_M_signed_sd": float(delta.std(ddof=1)),
                "delta_M_mean_ci_low": mean_ci[0],
                "delta_M_mean_ci_high": mean_ci[1],
                "delta_M_median_ci_low": median_ci[0],
                "delta_M_median_ci_high": median_ci[1],
                "H_abs_mean": float(np.abs(delta).mean()),
                "positive_n": int((delta > 0).sum()),
                "negative_n": int((delta < 0).sum()),
                "zero_n": int(np.isclose(delta, 0.0, atol=1e-12).sum()),
                "phase1_pass_n": int(group["phase1_pass_0_70"].sum()),
                "phase3_pass_n": int(group["phase3_pass_0_70"].sum()),
                "delta_frequency_mean_hz": float(
                    group["delta_frequency_signed_hz"].mean()
                ),
                "permutation_reps": PERMUTATION_REPS,
                "permutation_p_raw": p_perm,
                "wilcoxon_p_sensitivity": p_wilcoxon,
                "sham_corrected": False,
                "analysis_status": "exploratory_qualified",
            }
        )
    adjusted = holm_adjust(raw_p)
    for row, p_adjusted in zip(rows, adjusted):
        row["permutation_p_holm_4_scenarios"] = p_adjusted
    summary_df = pd.DataFrame(rows).sort_values("I1_pA")
    summary_df.to_csv(STATS_DIR / "paired_hysteresis_stats.csv", index=False)
    payload = {
        "primary_estimand_available": "phase3_M_ss - phase1_M_ss",
        "required_excess_effect_available": False,
        "missing_required_control": "sham protocol without high-current excursion",
        "confirmatory_status": "BLOCKED",
        "permutation_reps": PERMUTATION_REPS,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "rows": summary_df.to_dict(orient="records"),
    }
    write_json(STATS_DIR / "paired_hysteresis_stats.json", finite_or_none(payload))
    return per_seed, summary_df, payload


def analyze_protocol_transitions(per_seed: pd.DataFrame) -> pd.DataFrame:
    transition_prefixes = {
        "0_to_I1": "0→I₁",
        "I1_to_I2": "I₁→90",
        "I2_to_I1": "90→I₁",
        "I1_to_0": "I₁→0",
    }
    rows: list[dict[str, Any]] = []
    for scenario, group in per_seed.groupby("scenario", sort=False):
        for prefix, label in transition_prefixes.items():
            settle = pd.to_numeric(group[f"{prefix}_T_settle"], errors="coerce")
            observed = settle.dropna()
            rows.append(
                {
                    "scenario": scenario,
                    "I1_pA": float(group["i1"].iloc[0]),
                    "transition": label,
                    "n_seed": int(group["seed"].nunique()),
                    "M_pre_mean": float(group[f"{prefix}_M_pre"].mean()),
                    "M_pre_sd": float(group[f"{prefix}_M_pre"].std(ddof=1)),
                    "M_ss_mean": float(group[f"{prefix}_M_ss"].mean()),
                    "M_ss_sd": float(group[f"{prefix}_M_ss"].std(ddof=1)),
                    "delta_M_drop_mean": float(group[f"{prefix}_delta_M_drop"].mean()),
                    "delta_M_drop_sd": float(group[f"{prefix}_delta_M_drop"].std(ddof=1)),
                    "legacy_T_settle_observed_n": int(observed.size),
                    "legacy_T_settle_censored_n": int(settle.isna().sum()),
                    "legacy_T_settle_mean_observed_ms": (
                        float(observed.mean()) if observed.size else np.nan
                    ),
                    "legacy_T_settle_median_observed_ms": (
                        float(observed.median()) if observed.size else np.nan
                    ),
                    "muscle_jerk_mean": float(group[f"{prefix}_muscle_jerk"].mean()),
                    "muscle_jerk_sd": float(group[f"{prefix}_muscle_jerk"].std(ddof=1)),
                    "legacy_metric_warning": (
                        "T_settle is not the TZ event endpoint; missing values are censored"
                    ),
                }
            )
    summary = pd.DataFrame(rows).sort_values(["I1_pA", "transition"])
    summary.to_csv(PROCESSED_DIR / "v7_protocol_transition_summary.csv", index=False)
    return summary


def analyze_dense_hysteresis() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    dense = pd.read_csv(RAW_DIR / "v7_dense_raw.csv")
    dense = dense[dense["I"] <= 70.0].copy()
    pivot = dense.pivot_table(
        index=["seed", "I"], columns="branch", values="M_ss", aggfunc="first"
    ).dropna(subset=["up", "down"])
    pivot["delta_up_minus_down"] = pivot["up"] - pivot["down"]
    paired = pivot.reset_index()

    areas: list[dict[str, Any]] = []
    for seed, group in paired.groupby("seed"):
        ordered = group.sort_values("I")
        x = ordered["I"].to_numpy(float)
        delta = ordered["delta_up_minus_down"].to_numpy(float)
        signed = float(np.trapezoid(delta, x))
        absolute = float(np.trapezoid(np.abs(delta), x))
        areas.append(
            {
                "seed": int(seed),
                "I_min_pA": float(x.min()),
                "I_max_pA": float(x.max()),
                "n_paired_levels": int(len(x)),
                "loop_area_signed_pA_M": signed,
                "loop_area_abs_pA_M": absolute,
                "loop_area_signed_normalized": signed / 70.0,
                "loop_area_abs_normalized": absolute / 70.0,
            }
        )
    area_df = pd.DataFrame(areas)
    area_df.to_csv(PROCESSED_DIR / "v7_dense_hysteresis_per_seed.csv", index=False)

    target_levels = {12.0, 14.0, 16.0, 19.0, 25.0}
    rows: list[dict[str, Any]] = []
    raw_p: list[float] = []
    for index, (current, group) in enumerate(paired.groupby("I")):
        delta = group["delta_up_minus_down"].to_numpy(float)
        ci = bootstrap_ci(delta, np.mean, seed_offset=500 + index)
        p_perm = sign_permutation_p(delta, seed_offset=600 + index)
        row = {
            "I_pA": float(current),
            "n_seed": int(group["seed"].nunique()),
            "M_up_mean": float(group["up"].mean()),
            "M_up_sd": float(group["up"].std(ddof=1)),
            "M_down_mean": float(group["down"].mean()),
            "M_down_sd": float(group["down"].std(ddof=1)),
            "delta_up_minus_down_mean": float(delta.mean()),
            "delta_ci_low": ci[0],
            "delta_ci_high": ci[1],
            "permutation_p_raw": p_perm,
            "opposite_sides_M_0_70": bool(
                (group["up"].mean() >= PRIMARY_THRESHOLD)
                != (group["down"].mean() >= PRIMARY_THRESHOLD)
            ),
        }
        rows.append(row)
        if float(current) in target_levels:
            raw_p.append(p_perm)
    branch_df = pd.DataFrame(rows).sort_values("I_pA")
    target_mask = branch_df["I_pA"].isin(sorted(target_levels))
    target_adjusted = holm_adjust(
        branch_df.loc[target_mask, "permutation_p_raw"].astype(float).tolist()
    )
    branch_df["permutation_p_holm_targets"] = np.nan
    branch_df.loc[target_mask, "permutation_p_holm_targets"] = target_adjusted
    branch_df.to_csv(PROCESSED_DIR / "v7_dense_branch_summary.csv", index=False)

    abs_area = area_df["loop_area_abs_pA_M"].to_numpy(float)
    signed_area = area_df["loop_area_signed_pA_M"].to_numpy(float)
    branch_x = branch_df["I_pA"].to_numpy(float)
    branch_delta = branch_df["delta_up_minus_down_mean"].to_numpy(float)
    mean_branch_signed_area = float(np.trapezoid(branch_delta, branch_x))
    mean_branch_absolute_area = float(np.trapezoid(np.abs(branch_delta), branch_x))
    delta_matrix = (
        paired.pivot(index="seed", columns="I", values="delta_up_minus_down")
        .sort_index(axis=1)
        .to_numpy(float)
    )
    matrix_x = np.sort(paired["I"].unique().astype(float))
    rng = np.random.default_rng(RNG_SEED + 703)
    mean_branch_abs_boot = np.empty(BOOTSTRAP_REPS, dtype=float)
    batch = 500
    for start in range(0, BOOTSTRAP_REPS, batch):
        count = min(batch, BOOTSTRAP_REPS - start)
        indices = rng.integers(
            0, delta_matrix.shape[0], size=(count, delta_matrix.shape[0])
        )
        sampled_mean_curves = delta_matrix[indices].mean(axis=1)
        mean_branch_abs_boot[start : start + count] = np.trapezoid(
            np.abs(sampled_mean_curves), matrix_x, axis=1
        )
    mean_branch_abs_ci = np.quantile(mean_branch_abs_boot, [0.025, 0.975])
    payload = {
        "n_seed": int(area_df["seed"].nunique()),
        "integration_interval_pA": [0.0, 70.0],
        "sign_convention": "integral(M_up - M_down) dI",
        "mean_branch_signed_area_pA_M": mean_branch_signed_area,
        "mean_branch_absolute_area_pA_M": mean_branch_absolute_area,
        "mean_branch_absolute_area_ci": mean_branch_abs_ci.tolist(),
        "mean_branch_signed_area_normalized": mean_branch_signed_area / 70.0,
        "mean_branch_absolute_area_normalized": mean_branch_absolute_area / 70.0,
        "signed_area_mean_pA_M": float(signed_area.mean()),
        "signed_area_median_pA_M": float(np.median(signed_area)),
        "signed_area_mean_ci": bootstrap_ci(signed_area, np.mean, seed_offset=700),
        "absolute_area_mean_pA_M": float(abs_area.mean()),
        "absolute_area_median_pA_M": float(np.median(abs_area)),
        "absolute_area_mean_ci": bootstrap_ci(abs_area, np.mean, seed_offset=701),
        "signed_area_normalized_mean": float((signed_area / 70.0).mean()),
        "absolute_area_normalized_mean": float((abs_area / 70.0).mean()),
        "absolute_signed_area_mean_pA_M": float(np.abs(signed_area).mean()),
        "absolute_signed_area_mean_ci": bootstrap_ci(
            np.abs(signed_area), np.mean, seed_offset=704
        ),
        "signed_area_permutation_p": sign_permutation_p(signed_area, seed_offset=702),
        "opposite_side_levels_at_0_70": branch_df.loc[
            branch_df["opposite_sides_M_0_70"], "I_pA"
        ].astype(float).tolist(),
        "branch_targets": branch_df[
            branch_df["I_pA"].isin(sorted(target_levels))
        ].to_dict(orient="records"),
        "status": "exploratory; no sham and no randomized intervention comparison",
    }
    write_json(STATS_DIR / "dense_hysteresis_stats.json", finite_or_none(payload))
    return dense, branch_df, payload


def km_curve(durations: np.ndarray, events: np.ndarray, tau: float) -> tuple[pd.DataFrame, float]:
    durations = np.asarray(durations, dtype=float)
    events = np.asarray(events, dtype=bool)
    event_times = np.sort(np.unique(durations[(events) & (durations <= tau)]))
    survival = 1.0
    previous = 0.0
    rmst = 0.0
    rows: list[dict[str, Any]] = []
    for time in event_times:
        rmst += survival * (float(time) - previous)
        at_risk = int(np.count_nonzero(durations >= time))
        n_events = int(np.count_nonzero((durations == time) & events))
        n_censored = int(np.count_nonzero((durations == time) & ~events))
        if at_risk:
            survival *= 1.0 - n_events / at_risk
        rows.append(
            {
                "time_ms": float(time),
                "at_risk": at_risk,
                "events": n_events,
                "censored_at_time": n_censored,
                "survival": survival,
            }
        )
        previous = float(time)
    rmst += survival * max(0.0, tau - previous)
    if not rows or rows[-1]["time_ms"] < tau:
        rows.append(
            {
                "time_ms": tau,
                "at_risk": int(np.count_nonzero(durations >= tau)),
                "events": 0,
                "censored_at_time": int(np.count_nonzero((durations == tau) & ~events)),
                "survival": survival,
            }
        )
    return pd.DataFrame(rows), float(rmst)


def analyze_legacy_transitions() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    raw = pd.read_csv(RAW_DIR / "v7_transition_raw.csv")
    raw["precondition_pass"] = raw["M_pre"] >= PRIMARY_THRESHOLD
    raw["legacy_settle_event"] = raw["T_settle"].notna()
    raw["legacy_censored"] = ~raw["legacy_settle_event"]
    raw["censor_time_ms"] = 3000.0
    raw["legacy_observed_time_ms"] = raw["T_settle"].fillna(raw["censor_time_ms"])
    raw["endpoint_matches_TZ_established_state_definition"] = False
    raw.to_csv(PROCESSED_DIR / "v7_activation_transition_per_seed.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    survival_rows: list[pd.DataFrame] = []
    for (i_start, i_end), group in raw.groupby(["i_start", "i_end"]):
        curve, rmst = km_curve(
            group["legacy_observed_time_ms"].to_numpy(float),
            group["legacy_settle_event"].to_numpy(bool),
            tau=3000.0,
        )
        curve.insert(0, "i_end", float(i_end))
        curve.insert(0, "i_start", float(i_start))
        survival_rows.append(curve)
        summary_rows.append(
            {
                "i_start": float(i_start),
                "i_end": float(i_end),
                "n_seed": int(group["seed"].nunique()),
                "precondition_pass_n": int(group["precondition_pass"].sum()),
                "precondition_pass_fraction": float(group["precondition_pass"].mean()),
                "M_pre_mean": float(group["M_pre"].mean()),
                "legacy_settle_event_n": int(group["legacy_settle_event"].sum()),
                "legacy_censored_n": int(group["legacy_censored"].sum()),
                "legacy_censored_fraction": float(group["legacy_censored"].mean()),
                "legacy_rmst_0_3000_ms": rmst,
                "median_delta_M_drop": float(group["delta_M_drop"].median()),
                "safe_under_TZ_definition": False,
                "reason": "legacy 2 s start hold; no confirmed stationary start; endpoint differs",
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["i_start", "i_end"])
    survival = pd.concat(survival_rows, ignore_index=True)
    summary.to_csv(PROCESSED_DIR / "v7_activation_transition_summary.csv", index=False)
    survival.to_csv(PROCESSED_DIR / "v7_transition_survival_legacy.csv", index=False)

    core = raw[
        raw["i_start"].isin(CORE_TRANSITION_LEVELS)
        & raw["i_end"].isin(CORE_TRANSITION_LEVELS)
    ]
    payload = {
        "map_type": "legacy activation map; not an established-state transition map",
        "overall": {
            "n_rows": int(len(raw)),
            "n_pairs": int(raw[["i_start", "i_end"]].drop_duplicates().shape[0]),
            "n_seed": int(raw["seed"].nunique()),
            "M_pre_mean": float(raw["M_pre"].mean()),
            "precondition_pass_n": int(raw["precondition_pass"].sum()),
            "legacy_censored_n": int(raw["legacy_censored"].sum()),
        },
        "core_5x5_existing_subset": {
            "levels": list(CORE_TRANSITION_LEVELS),
            "n_rows": int(len(core)),
            "n_pairs": int(core[["i_start", "i_end"]].drop_duplicates().shape[0]),
            "n_seed_per_pair": sorted(core.groupby(["i_start", "i_end"])["seed"].nunique().unique().tolist()),
            "M_pre_mean": float(core["M_pre"].mean()),
            "precondition_pass_n": int(core["precondition_pass"].sum()),
            "legacy_censored_n": int(core["legacy_censored"].sum()),
        },
        "required_new_map_status": "BLOCKED",
        "missing": [
            "adaptive preconditioning up to 12 s",
            "40 new seed per pair",
            "10 s post-switch observation",
            "M_dyn >= 0.70 continuously for 500 ms endpoint",
        ],
    }
    write_json(PROCESSED_DIR / "v7_transition_audit.json", finite_or_none(payload))
    return raw, summary, payload


def make_figures(
    sensitivity: pd.DataFrame,
    v6_summary: dict[str, Any],
    paired_summary: pd.DataFrame,
    dense: pd.DataFrame,
    transition_summary: pd.DataFrame,
) -> None:
    plt.rcParams.update(
        {"font.size": 9, "figure.dpi": 130, "svg.hashsalt": RUN_ID}
    )

    def save_pair(fig: plt.Figure, stem: str) -> None:
        fig.savefig(
            FIGURES_DIR / f"{stem}.png",
            bbox_inches="tight",
            metadata={"Software": f"article1 revalidation {RUN_ID}"},
        )
        fig.savefig(
            FIGURES_DIR / f"{stem}.svg",
            bbox_inches="tight",
            metadata={
                "Creator": f"article1 revalidation {RUN_ID}",
                "Date": "2026-08-30T15:39:06Z",
            },
        )

    fig, ax1 = plt.subplots(figsize=(6.8, 4.2))
    ax1.plot(sensitivity["M_threshold"], sensitivity["n_points"], "o-", color="#0173B2")
    ax1.set_xlabel("Порог классификационного скора M")
    ax1.set_ylabel("Число точек L2 выше порога", color="#0173B2")
    ax1.tick_params(axis="y", labelcolor="#0173B2")
    ax1.axvline(PRIMARY_THRESHOLD, color="#CC78BC", linestyle="--", label="Основной порог 0,70")
    ax2 = ax1.twinx()
    ax2.plot(
        sensitivity["M_threshold"],
        sensitivity["components_4"],
        "s-",
        color="#DE8F05",
        label="4-соседство",
    )
    ax2.plot(
        sensitivity["M_threshold"],
        sensitivity["components_8"],
        "^-",
        color="#029E73",
        label="8-соседство",
    )
    ax2.set_ylabel("Число компонент связности")
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="best", frameon=False)
    ax1.set_title("Чувствительность геометрии рабочей области к порогу M")
    fig.tight_layout()
    save_pair(fig, "threshold_sensitivity")
    plt.close(fig)

    long_df = pd.read_csv(RAW_DIR / "v6_long_summary.csv")
    fig, ax = plt.subplots(figsize=(5.3, 4.5))
    ax.scatter(long_df["M_short"], long_df["M_full_55s"], s=12, alpha=0.55, color="#0173B2")
    ax.axhline(PRIMARY_THRESHOLD, color="#CC78BC", linestyle="--")
    ax.axvline(PRIMARY_THRESHOLD, color="#CC78BC", linestyle="--")
    ax.plot([0, 1], [0, 1], color="0.45", linewidth=1)
    ax.set(xlabel="M короткого скрининга", ylabel="M за последние 55 с", xlim=(0, 1.02), ylim=(0, 1.02))
    ax.set_title("Долговременная проверка выбранных точек (seed 0)")
    fig.tight_layout()
    save_pair(fig, "long_run_short_vs_full")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(len(paired_summary))
    means = paired_summary["delta_M_signed_mean"].to_numpy(float)
    low = paired_summary["delta_M_mean_ci_low"].to_numpy(float)
    high = paired_summary["delta_M_mean_ci_high"].to_numpy(float)
    ax.errorbar(
        x,
        means,
        yerr=np.vstack([means - low, high - means]),
        fmt="o",
        capsize=4,
        color="#0173B2",
    )
    ax.axhline(0.0, color="0.4", linewidth=1)
    ax.set_xticks(x, [f"{value:g}" for value in paired_summary["I1_pA"]])
    ax.set_xlabel("I₁, пА")
    ax.set_ylabel("Среднее ΔM = M(фаза 3) − M(фаза 1), 95% bootstrap CI")
    ax.set_title("Парная зависимость от предыстории после экскурсии к 90 пА")
    ax.text(
        0.01,
        0.02,
        "Exploratory: sham-контроль отсутствует; 90 пА — OOD",
        transform=ax.transAxes,
        fontsize=8,
    )
    fig.tight_layout()
    save_pair(fig, "paired_history_signed_delta")
    plt.close(fig)

    branch = (
        dense.groupby(["branch", "I"], as_index=False)
        .agg(M_mean=("M_ss", "mean"), M_sem=("M_ss", "sem"))
        .sort_values(["branch", "I"])
    )
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    for name, color in (("up", "#0173B2"), ("down", "#DE8F05")):
        sub = branch[branch["branch"] == name]
        ax.plot(sub["I"], sub["M_mean"], "o-", markersize=3, color=color, label=name)
        ax.fill_between(
            sub["I"],
            sub["M_mean"] - 1.96 * sub["M_sem"],
            sub["M_mean"] + 1.96 * sub["M_sem"],
            color=color,
            alpha=0.18,
        )
    ax.axvspan(20.0, 70.0, color="0.85", alpha=0.35, label="OOD > 20 пА")
    ax.axvline(20.0, color="0.5", linewidth=1, linestyle=":")
    ax.axhline(PRIMARY_THRESHOLD, color="#CC78BC", linestyle="--", label="M = 0,70")
    ax.set(xlabel="Ток, пА", ylabel="Классификационный скор M", xlim=(0, 70), ylim=(-0.02, 1.02))
    ax.set_title("Плотная лестница: среднее и 95% ДИ (±1,96 SEM), n=400")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_pair(fig, "dense_hysteresis_400seed")
    plt.close(fig)

    levels = sorted(transition_summary["i_start"].unique())
    matrix_pre = transition_summary.pivot(
        index="i_start", columns="i_end", values="precondition_pass_fraction"
    ).reindex(index=levels, columns=levels)
    matrix_cens = transition_summary.pivot(
        index="i_start", columns="i_end", values="legacy_censored_fraction"
    ).reindex(index=levels, columns=levels)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), constrained_layout=True)
    im0 = axes[0].imshow(matrix_pre.to_numpy(float), vmin=0, vmax=1, origin="lower", cmap="viridis")
    axes[0].set_title("Доля стартов с M_pre ≥ 0,70")
    im1 = axes[1].imshow(matrix_cens.to_numpy(float), vmin=0, vmax=1, origin="lower", cmap="magma")
    axes[1].set_title("Доля legacy T_settle с цензурированием")
    tick_positions = np.arange(len(levels))
    tick_labels = [f"{value:g}" for value in levels]
    for axis in axes:
        axis.set_xticks(tick_positions, tick_labels, rotation=45, ha="right")
        axis.set_yticks(tick_positions, tick_labels)
        axis.set_xlabel("I_end, пА")
        axis.set_ylabel("I_start, пА")
    fig.colorbar(im0, ax=axes[0], shrink=0.85)
    fig.colorbar(im1, ax=axes[1], shrink=0.85)
    save_pair(fig, "legacy_transition_audit")
    plt.close(fig)


def write_model_card(model_hash: str, feature_names: list[str]) -> None:
    metrics = json.loads((RAW_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    text = f"""# Карточка метрики M

Статус: **классификационный скор, не калиброванная вероятность**.

- Канонический артефакт аудита: `raw/model.joblib`
- SHA-256: `{model_hash}`
- Алгоритм: HistGradientBoostingClassifier, выход `predict_proba[:, 1]`
- Обучающая DC-выборка: 304 размеченных наблюдения, диапазон тока 0–20 пА
- OOF AUC: {metrics['oof_auc']:.4f}; OOF accuracy: {metrics['oof_accuracy']:.4f}
- Порог обучения в исходном отчёте: 0,50
- Зафиксированный основной порог статьи 1: 0,70
- Признаки ({len(feature_names)}): {', '.join(feature_names)}

Ограничения:

1. Независимая вероятностная калибровка и reliability-анализ не выполнялись.
2. Односекундные окна `M_dyn` не имеют отдельной слепой валидации.
3. Все токи выше 20 пА, включая 25–70 и 90 пА, находятся вне подтверждённого DC-диапазона; соответствующие значения M считаются OOD-диагностикой.
4. В рукописи допустим термин «классификационный скор M», но не «вероятность».
"""
    (STATS_DIR / "metric_model_card.md").write_text(text, encoding="utf-8")


def write_provenance(
    inventory: dict[str, dict[str, Any]],
    snapshot: dict[str, Any],
    smoke: dict[str, Any],
    env_rows: list[str],
) -> dict[str, Any]:
    commit, dirty = source_commit()
    feature_names, feature_hash = feature_schema_hash()
    model_hash = inventory["model.joblib"]["sha256"]
    report = {
        "run_id": RUN_ID,
        "status": "BLOCKED",
        "status_reason": "source Git commit is unavailable; preserved v6 lacks per-seed outputs",
        "source_commit": commit,
        "dirty_worktree": dirty,
        "code_snapshot": snapshot,
        "environment_lock": "environment_lock.txt",
        "environment_package_count": len(env_rows),
        "command_template": (
            r".\SpikingNN\.venv\Scripts\python.exe "
            r"article1_revalidation\20260830_183906_nogit\reproduce_offline.py"
        ),
        "model_hash": model_hash,
        "feature_schema": feature_names,
        "feature_schema_hash": feature_hash,
        "metric_threshold": PRIMARY_THRESHOLD,
        "classifier_valid_domain_pA": [0.0, 20.0],
        "smoke_test": smoke,
        "inputs": inventory,
    }
    write_json(QA_DIR / "provenance_report.json", finite_or_none(report))
    write_model_card(model_hash, feature_names)
    return report


def write_manifest(provenance: dict[str, Any]) -> None:
    manifest = {
        "run_id": RUN_ID,
        "protocol_id": "article1_offline_revalidation_preserved_outputs_v1",
        "created_at_local": "2026-08-30T18:39:06+03:00",
        "source_commit": provenance["source_commit"],
        "dirty_worktree": provenance["dirty_worktree"],
        "source_snapshot_sha256": provenance["code_snapshot"]["snapshot_sha256"],
        "command": provenance["command_template"],
        "python": sys.version,
        "packages": "environment_lock.txt",
        "os": platform.platform(),
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER"),
        "dt_ms": 0.1,
        "analysis": {
            "primary_M_threshold": PRIMARY_THRESHOLD,
            "threshold_sensitivity": SENSITIVITY_THRESHOLDS.tolist(),
            "bootstrap_reps": BOOTSTRAP_REPS,
            "permutation_reps": PERMUTATION_REPS,
            "rng_seed": RNG_SEED,
        },
        "seeds": {
            "v6_aggregates": "not available per seed",
            "v6_long_run": [0],
            "v7_phase_pairing": list(range(100)),
            "v7_dense_staircase": list(range(400)),
            "v7_legacy_transition_map": list(range(10)),
            "development_confirmatory_split": None,
        },
        "model_hash": provenance["model_hash"],
        "feature_schema_hash": provenance["feature_schema_hash"],
        "metric_threshold": PRIMARY_THRESHOLD,
        "classifier_valid_domain_pA": [0.0, 20.0],
        "status": "BLOCKED",
    }
    write_json(RUN_DIR / "manifest.json", finite_or_none(manifest))


def write_qa(
    v6_summary: dict[str, Any],
    paired_payload: dict[str, Any],
    transition_payload: dict[str, Any],
) -> None:
    checks = [
        {
            "check": "provenance_complete",
            "status": "FAIL",
            "reason": "Git repository/source commit absent; snapshot hash is not a commit.",
        },
        {
            "check": "run_isolation",
            "status": "PASS",
            "reason": "All recalculations and new figures read copied inputs under raw/.",
        },
        {
            "check": "narrow_grid_exact",
            "status": "FAIL",
            "reason": "Aggregate tracing/L0 grids match, but mandatory per-seed v6 CSV are absent.",
        },
        {
            "check": "refinement_lineage_valid",
            "status": "FAIL",
            "reason": "Preserved L1/L2 have no parent_point_id or run_id fields.",
        },
        {
            "check": "no_hot_zone_stops",
            "status": "FAIL",
            "reason": "Wide scan has zero hot L0 points but non-empty downstream data.",
        },
        {
            "check": "threshold_consistent",
            "status": "PASS",
            "reason": "Primary analyses use M_th=0.70; 0.50–0.90 are sensitivity only.",
        },
        {
            "check": "per_seed_pairing_complete",
            "status": "PASS",
            "reason": "Preserved v7 phase1/phase3 and dense up/down rows are complete for their saved seeds.",
        },
        {
            "check": "sham_control_present",
            "status": "FAIL",
            "reason": paired_payload["missing_required_control"],
        },
        {
            "check": "censoring_preserved",
            "status": "PASS",
            "reason": "Legacy missing T_settle retained as censored; never replaced by observed 3000 ms.",
        },
        {
            "check": "figure_inputs_hashed",
            "status": "PASS",
            "reason": "New figures are generated from hashed copied inputs.",
        },
        {
            "check": "numbers_reproduce",
            "status": "PASS",
            "reason": "Machine-readable summaries are generated by reproduce_offline.py.",
        },
        {
            "check": "claim_strength_valid",
            "status": "PASS",
            "reason": "Proposed language is limited to preserved exploratory evidence and explicit blockers.",
        },
    ]
    points = [
        {
            "editorial_point": 89,
            "status": "BLOCKED",
            "evidence": "The narrow aggregate set is present and recalculated, but per-seed v6 data and original run_id/commit are absent.",
        },
        {
            "editorial_point": 90,
            "status": "FAIL",
            "evidence": "The wide scan violates no-hot-zone lineage and saved rows lack parent identifiers.",
        },
        {
            "editorial_point": 91,
            "status": "PASS",
            "evidence": "v5 is explicitly excluded from every primary claim as a different incomplete pilot.",
        },
        {
            "editorial_point": 92,
            "status": "BLOCKED",
            "evidence": (
                "M_th=0.70 and aggregate 0.50–0.90 sensitivity are reproducible, "
                "but long-run data do not cover the additional L2 points selected below 0.70."
            ),
        },
        {
            "editorial_point": 93,
            "status": "BLOCKED",
            "evidence": "M is correctly named a score, but 1 s M_dyn and OOD 90 pA lack independent validation.",
        },
        {
            "editorial_point": 94,
            "status": "BLOCKED",
            "evidence": "Signed paired metrics are reconstructed, but sham and preregistered confirmatory seeds are absent.",
        },
        {
            "editorial_point": 95,
            "status": "BLOCKED",
            "evidence": "The legacy activation map has no valid starts; the required established-state 5x5 map was not run.",
        },
        {
            "editorial_point": 96,
            "status": "PASS",
            "evidence": "The unsupported reduction/overcoming claim is removed; branch choice remains a hypothesis.",
        },
    ]
    validation = {
        "run_id": RUN_ID,
        "overall_status": "BLOCKED",
        "rule": "Any unresolved P0 prevents PASS.",
        "checks": checks,
        "editorial_points": points,
        "key_blocked_outputs": {
            "v6_per_seed": not v6_summary["grid_checks"]["tracing_per_seed_available"],
            "v7_sham": paired_payload["required_excess_effect_available"] is False,
            "established_state_map": transition_payload["required_new_map_status"],
            "intervention_experiment": "BLOCKED",
        },
    }
    write_json(QA_DIR / "article1_validation_report.json", validation)


def write_claim_evidence_map(provenance: dict[str, Any]) -> None:
    def evidence(*relative_paths: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for relative_path in relative_paths:
            path = RUN_DIR / relative_path
            rows.append(
                {
                    "path": relative_path,
                    "sha256": sha256_file(path) if path.is_file() else None,
                }
            )
        return rows

    common = {
        "run_id": RUN_ID,
        "source_commit": provenance["source_commit"],
        "source_snapshot_sha256": provenance["code_snapshot"]["snapshot_sha256"],
    }
    claims = [
        {
            **common,
            "claim_id": "A1-V6-REGION-001",
            "quote": (
                "В агрегированном L2-наборе 573 точки имели M≥0,70; "
                "центр 13,823/13,926 пА, PCA 55,53/44,47%."
            ),
            "evidence": evidence(
                "raw/v6_L2.csv",
                "processed/v6_recalculated_summary.json",
                "processed/threshold_sensitivity.csv",
            ),
            "producer": "reproduce_offline.py::analyze_v6",
            "status": "qualified",
            "allowed_strength": "recalculated preserved aggregate result",
            "limitation": "v6 per-seed rows and original run_id/commit are absent",
        },
        {
            **common,
            "claim_id": "A1-V6-TOPOLOGY-002",
            "quote": (
                "При M_th=0,70 компоненты 4-соседства имеют размеры "
                "569, 2, 1, 1; при 8-соседстве — одна компонента из 573 точек."
            ),
            "evidence": evidence(
                "raw/v6_L2.csv",
                "processed/v6_recalculated_summary.json",
            ),
            "producer": "reproduce_offline.py::connected_components",
            "status": "qualified",
            "allowed_strength": "descriptive topology at the fixed primary threshold",
            "limitation": "boundary topology changes at sensitivity thresholds",
        },
        {
            **common,
            "claim_id": "A1-V6-THRESHOLD-003",
            "quote": (
                "Число точек меняется от 629 при M_th=0,50 до 410 при 0,90; "
                "при 0,80 область имеет три 8-связные компоненты."
            ),
            "evidence": evidence(
                "processed/threshold_sensitivity.csv",
                "figures/threshold_sensitivity.png",
                "figures/threshold_sensitivity.svg",
            ),
            "producer": "reproduce_offline.py::analyze_v6/make_figures",
            "status": "supported",
            "allowed_strength": "reproducible threshold-sensitivity finding",
            "limitation": "sensitivity uses preserved aggregate L2",
        },
        {
            **common,
            "claim_id": "A1-V6-LONG-004",
            "quote": (
                "Для seed 0 средний M за 55 с равен 0,9961; "
                "572 из 573 точек сохраняют M≥0,70."
            ),
            "evidence": evidence(
                "raw/v6_long_summary.csv",
                "processed/v6_recalculated_summary.json",
                "figures/long_run_short_vs_full.png",
            ),
            "producer": "reproduce_offline.py::analyze_v6/make_figures",
            "status": "qualified",
            "allowed_strength": "single-seed long-horizon persistence",
            "limitation": "no independent long-run seeds",
        },
        {
            **common,
            "claim_id": "A1-V6-WIDE-005",
            "quote": (
                "Широкий 0–1600 пА прогон имеет ноль hot-точек L0, "
                "но непустые L1/L2, поэтому исключён из основных выводов."
            ),
            "evidence": evidence(
                "raw/v6_wide_L0.csv",
                "raw/v6_wide_L1.csv",
                "raw/v6_wide_L2.csv",
                "processed/v6_recalculated_summary.json",
            ),
            "producer": "reproduce_offline.py::analyze_v6",
            "status": "supported",
            "allowed_strength": "negative lineage audit",
            "limitation": "the flawed wide run was not rerun",
        },
        {
            **common,
            "claim_id": "A1-V5-STATUS-006",
            "quote": "Пилот v5 исключён из доказательной цепочки.",
            "evidence": evidence(
                "raw/v5_tracing.csv",
                "raw/v5_L0.csv",
                "processed/v6_recalculated_summary.json",
            ),
            "producer": "reproduce_offline.py::analyze_v6",
            "status": "supported",
            "allowed_strength": "evidence exclusion decision",
            "limitation": "v5 was not independently replicated",
        },
        {
            **common,
            "claim_id": "A1-V7-PHASE-007",
            "quote": (
                "Средние M первой I1-фазы равны 0,000016; 0,1113; "
                "0,1657; 0,4342 для 3; 7,5; 14; 19 пА."
            ),
            "evidence": evidence(
                "raw/v7_per_seed.csv",
                "stats/paired_hysteresis_stats.csv",
                "processed/v7_protocol_transition_summary.csv",
            ),
            "producer": "reproduce_offline.py::analyze_v7_paired",
            "status": "qualified",
            "allowed_strength": "descriptive result for preserved 100-seed series",
            "limitation": "limited hold, 1 s M_dyn not independently validated",
        },
        {
            **common,
            "claim_id": "A1-V7-SIGNED-008",
            "quote": (
                "Средняя signed ΔM равна 0,2573 при 14 пА и 0,1085 "
                "при 19 пА; оба mean bootstrap CI исключают ноль."
            ),
            "evidence": evidence(
                "processed/v7_paired_per_seed.csv",
                "stats/paired_hysteresis_stats.json",
                "figures/paired_history_signed_delta.png",
            ),
            "producer": "reproduce_offline.py::analyze_v7_paired",
            "status": "qualified",
            "allowed_strength": "exploratory history dependence after OOD excursion",
            "limitation": "no sham correction or held-out confirmatory seeds",
        },
        {
            **common,
            "claim_id": "A1-V7-LOOP-009",
            "quote": (
                "По 400 seed mean absolute loop area равна 12,229 пА·M, "
                "mean signed area — 0,394 пА·M."
            ),
            "evidence": evidence(
                "raw/v7_dense_raw.csv",
                "processed/v7_dense_hysteresis_per_seed.csv",
                "stats/dense_hysteresis_stats.json",
                "figures/dense_hysteresis_400seed.png",
            ),
            "producer": "reproduce_offline.py::analyze_dense_hysteresis",
            "status": "qualified",
            "allowed_strength": "individual trajectory dependence with heterogeneous sign",
            "limitation": (
                "no sham/randomized intervention; levels above 20 pA and the "
                "preceding 90 pA peak are OOD"
            ),
        },
        {
            **common,
            "claim_id": "A1-V7-TRANSITION-010",
            "quote": (
                "Ни один из 1440 legacy-стартов не имеет M_pre≥0,70; "
                "карта не является established-state картой."
            ),
            "evidence": evidence(
                "raw/v7_transition_raw.csv",
                "processed/v7_transition_audit.json",
                "figures/legacy_transition_audit.png",
            ),
            "producer": "reproduce_offline.py::analyze_legacy_transitions",
            "status": "supported",
            "allowed_strength": "negative audit of the legacy transition map",
            "limitation": "required new 5×5 protocol has not been run",
        },
        {
            **common,
            "claim_id": "A1-HYST-REDUCTION-011",
            "quote": "Гистерезис уменьшен или преодолён.",
            "evidence": evidence(
                "qa/article1_validation_report.json",
                "decision_log.md",
                "manuscript_patch/proposed_article1_patch.md",
            ),
            "producer": "evidence audit against TZ section 6.8",
            "status": "rejected",
            "allowed_strength": "only observation of history dependence",
            "limitation": "paired reset/ramp/history-aware/closed-loop/control data are absent",
        },
        {
            **common,
            "claim_id": "A1-HYST-CONCLUSION-012",
            "quote": (
                "Уменьшение или преодоление гистерезиса текущими данными "
                "не подтверждено."
            ),
            "evidence": evidence(
                "qa/article1_validation_report.json",
                "stats/dense_hysteresis_stats.json",
                "manuscript_patch/proposed_article1_patch.md",
            ),
            "producer": "evidence audit against TZ section 6.8",
            "status": "supported",
            "allowed_strength": "negative conclusion; history dependence only",
            "limitation": "a future intervention experiment may change this conclusion",
        },
    ]
    figures = [
        {
            **common,
            "claim_id": f"A1-FIG-{index:03d}",
            "figure": path,
            "sha256": sha256_file(RUN_DIR / path),
            "status": status,
            "producer": "reproduce_offline.py::make_figures",
        }
        for index, (path, status) in enumerate(
            [
                ("figures/threshold_sensitivity.png", "supported"),
                ("figures/long_run_short_vs_full.png", "qualified"),
                ("figures/paired_history_signed_delta.png", "qualified"),
                ("figures/dense_hysteresis_400seed.png", "qualified"),
                ("figures/legacy_transition_audit.png", "supported"),
            ],
            start=1,
        )
    ]
    payload = {
        "run_id": RUN_ID,
        "overall_status": "BLOCKED",
        "claims": claims,
        "figures": figures,
    }
    write_json(QA_DIR / "article1_claim_evidence_map.json", payload)


def write_merged_manuscript_copy() -> None:
    source = (RAW_DIR / "source_manuscript.md").read_text(encoding="utf-8")
    proposed = (PATCH_DIR / "proposed_article1_patch.md").read_text(encoding="utf-8")
    editorial_checks = (PATCH_DIR / "unresolved_editorial_checks.md").read_text(
        encoding="utf-8"
    )
    source_article1_marker = "# Статья 1."
    source_article2_marker = "# Статья 2."
    proposed_article1_marker = "# Статья 1."
    if source_article1_marker not in source or source_article2_marker not in source:
        raise RuntimeError("Could not locate article boundaries in source manuscript")
    if proposed_article1_marker not in proposed:
        raise RuntimeError("Could not locate article 1 in proposed patch")
    preamble = source[: source.index(source_article1_marker)].rstrip()
    article1 = proposed[proposed.index(proposed_article1_marker) :].strip()
    articles2_and_3 = source[source.index(source_article2_marker) :].lstrip()
    merged = (
        f"{preamble}\n\n{article1}\n\n{editorial_checks.strip()}"
        f"\n\n---\n\n{articles2_and_3}"
    )
    target = PATCH_DIR / "Три_раздела_Результаты_для_статей_предлагаемая_редакция.md"
    target.write_text(merged, encoding="utf-8")


def run_automated_assertions(inventory: dict[str, dict[str, Any]]) -> None:
    tracing = pd.read_csv(RAW_DIR / "v6_tracing.csv")
    l0 = pd.read_csv(RAW_DIR / "v6_L0.csv")
    l2 = pd.read_csv(RAW_DIR / "v6_L2.csv")
    long_summary = pd.read_csv(RAW_DIR / "v6_long_summary.csv")
    paired = pd.read_csv(PROCESSED_DIR / "v7_paired_per_seed.csv")
    dense = pd.read_csv(RAW_DIR / "v7_dense_raw.csv")
    transition = pd.read_csv(RAW_DIR / "v7_transition_raw.csv")
    patch_text = (PATCH_DIR / "proposed_article1_patch.md").read_text(encoding="utf-8")
    merged_text = (
        PATCH_DIR / "Три_раздела_Результаты_для_статей_предлагаемая_редакция.md"
    ).read_text(encoding="utf-8")
    claims = json.loads(
        (QA_DIR / "article1_claim_evidence_map.json").read_text(encoding="utf-8")
    )

    l2_primary = l2[l2["M_mean"] >= PRIMARY_THRESHOLD]
    l2_keys = {
        (round(float(row.i_flex), 6), round(float(row.i_ext), 6))
        for row in l2_primary.itertuples()
    }
    long_keys = {
        (round(float(row.i_flex), 6), round(float(row.i_ext), 6))
        for row in long_summary.itertuples()
    }
    trace_values = np.sort(tracing["i_flex"].unique())
    dense_counts = dense.groupby("seed")["step"].nunique()
    transition_counts = transition.groupby(["i_start", "i_end"])["seed"].nunique()
    claim_evidence_complete = all(
        item.get("sha256")
        for claim in claims["claims"]
        for item in claim.get("evidence", [])
    )
    source_unchanged = (
        sha256_file(PROJECT_ROOT / "Три_раздела_Результаты_для_статей.md")
        == inventory["source_manuscript.md"]["sha256"]
    )

    assertions = [
        {
            "name": "all_required_inputs_copied",
            "passed": inventory["_missing"]["paths"] == [],
            "observed": inventory["_missing"]["paths"],
            "expected": [],
        },
        {
            "name": "source_manuscript_not_modified",
            "passed": source_unchanged,
            "observed": source_unchanged,
            "expected": True,
        },
        {
            "name": "v6_tracing_exact",
            "passed": bool(
                len(trace_values) == 51
                and np.isclose(trace_values.min(), 0.0)
                and np.isclose(trace_values.max(), 20.0)
                and np.allclose(np.diff(trace_values), 0.4)
                and tracing["i_ext"].nunique() == 1
                and np.isclose(tracing["i_ext"].iloc[0], 10.0)
            ),
            "observed": {
                "n": int(len(trace_values)),
                "min": float(trace_values.min()),
                "max": float(trace_values.max()),
                "fixed_i_ext": sorted(tracing["i_ext"].unique().astype(float).tolist()),
            },
            "expected": "51 values 0..20 step 0.4; I_ext=10",
        },
        {
            "name": "v6_L0_exact",
            "passed": bool(
                len(l0) == 121 and l0[["i_flex", "i_ext"]].drop_duplicates().shape[0] == 121
            ),
            "observed": {
                "rows": int(len(l0)),
                "unique_pairs": int(
                    l0[["i_flex", "i_ext"]].drop_duplicates().shape[0]
                ),
            },
            "expected": {"rows": 121, "unique_pairs": 121},
        },
        {
            "name": "v6_primary_count",
            "passed": len(l2_primary) == 573,
            "observed": int(len(l2_primary)),
            "expected": 573,
        },
        {
            "name": "v6_long_subset_exact",
            "passed": l2_keys == long_keys,
            "observed": {
                "l2_primary": len(l2_keys),
                "long": len(long_keys),
                "symmetric_difference": len(l2_keys ^ long_keys),
            },
            "expected": {"l2_primary": 573, "long": 573, "symmetric_difference": 0},
        },
        {
            "name": "v7_phase_pairing_complete",
            "passed": bool(
                len(paired) == 400
                and paired.groupby("scenario")["seed"].nunique().eq(100).all()
                and paired[["phase1_M_ss", "phase3_M_ss"]].notna().all().all()
            ),
            "observed": {
                "rows": int(len(paired)),
                "seed_per_scenario": paired.groupby("scenario")["seed"]
                .nunique()
                .to_dict(),
            },
            "expected": "400 rows; 100 paired seed per scenario",
        },
        {
            "name": "v7_dense_complete",
            "passed": bool(
                dense["seed"].nunique() == 400
                and len(dense) == 12_400
                and dense_counts.eq(31).all()
            ),
            "observed": {
                "rows": int(len(dense)),
                "seed": int(dense["seed"].nunique()),
                "min_steps": int(dense_counts.min()),
                "max_steps": int(dense_counts.max()),
            },
            "expected": "400 seed × 31 steps = 12400",
        },
        {
            "name": "v7_legacy_transition_complete",
            "passed": bool(
                len(transition) == 1440
                and transition[["i_start", "i_end"]].drop_duplicates().shape[0] == 144
                and transition_counts.eq(10).all()
            ),
            "observed": {
                "rows": int(len(transition)),
                "pairs": int(
                    transition[["i_start", "i_end"]].drop_duplicates().shape[0]
                ),
                "seed_per_pair": sorted(transition_counts.unique().astype(int).tolist()),
            },
            "expected": "144 pairs × 10 seed = 1440",
        },
        {
            "name": "manuscript_numbers_linked",
            "passed": all(
                token in patch_text
                for token in (
                    "573 точки",
                    "0,9961",
                    "0,2573",
                    "12{,}229",
                    "Ни в одной из 1440",
                )
            ),
            "observed": {
                token: token in patch_text
                for token in (
                    "573 точки",
                    "0,9961",
                    "0,2573",
                    "12{,}229",
                    "Ни в одной из 1440",
                )
            },
            "expected": True,
        },
        {
            "name": "unresolved_editorial_checks_retained",
            "passed": bool(
                "Итоговый статус ревалидации" in merged_text
                and "**89 — BLOCKED.**" in merged_text
                and "**96 — PASS только по пути снятия сильного утверждения.**"
                in merged_text
            ),
            "observed": "checked editorial status block in merged manuscript copy",
            "expected": True,
        },
        {
            "name": "claim_evidence_hashes_complete",
            "passed": claim_evidence_complete,
            "observed": claim_evidence_complete,
            "expected": True,
        },
        {
            "name": "figure_pairs_present",
            "passed": all(
                (FIGURES_DIR / f"{stem}.{suffix}").is_file()
                for stem in (
                    "threshold_sensitivity",
                    "long_run_short_vs_full",
                    "paired_history_signed_delta",
                    "dense_hysteresis_400seed",
                    "legacy_transition_audit",
                )
                for suffix in ("png", "svg")
            ),
            "observed": "checked 5 PNG/SVG pairs",
            "expected": True,
        },
    ]
    payload = {
        "run_id": RUN_ID,
        "all_internal_assertions_passed": all(row["passed"] for row in assertions),
        "note": "Internal reproducibility checks do not override acceptance blockers.",
        "assertions": assertions,
    }
    write_json(QA_DIR / "automated_assertions.json", finite_or_none(payload))
    failed = [row["name"] for row in assertions if not row["passed"]]
    if failed:
        raise RuntimeError(f"Internal assertions failed: {failed}")


def write_artifact_index() -> None:
    artifacts: list[dict[str, Any]] = []
    for directory in (PROCESSED_DIR, STATS_DIR, FIGURES_DIR, PATCH_DIR, QA_DIR):
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.name in {"artifact_index.json", "checksums.sha256"}:
                continue
            artifacts.append(
                {
                    "path": str(path.relative_to(RUN_DIR)).replace("\\", "/"),
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    for name in (
        "BLOCKED_PROVENANCE.md",
        "reproduction_report.md",
        "final_agent_report.md",
        "decision_log.md",
        "manifest.json",
        "environment_lock.txt",
        "reproduce_offline.py",
    ):
        path = RUN_DIR / name
        if path.is_file():
            artifacts.append(
                {
                    "path": name,
                    "sha256": sha256_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    artifacts.sort(key=lambda item: item["path"])
    write_json(QA_DIR / "artifact_index.json", artifacts)
    checksum_lines = [
        f"{item['sha256']}  {item['path']}" for item in artifacts
    ]
    (QA_DIR / "checksums.sha256").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline, immutable revalidation of preserved article-1 outputs"
    )
    parser.add_argument(
        "--refresh-raw",
        action="store_true",
        help="Copy the current source artifacts into raw/ before recalculation",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Do not execute the simulator/model schema smoke test",
    )
    args = parser.parse_args()

    ensure_dirs()
    inventory = copy_inputs(refresh=args.refresh_raw)
    snapshot = tree_snapshot()
    env_rows = environment_lock()
    smoke = (
        {"status": "SKIPPED", "purpose": "explicit --skip-smoke"}
        if args.skip_smoke
        else smoke_test()
    )
    dense_source = pd.read_csv(RAW_DIR / "v7_dense_raw.csv")
    v6_summary, sensitivity = analyze_v6(dense_source)
    paired_per_seed, paired_summary, paired_payload = analyze_v7_paired()
    transition_protocol_summary = analyze_protocol_transitions(paired_per_seed)
    dense, _, dense_payload = analyze_dense_hysteresis()
    _, transition_summary, transition_payload = analyze_legacy_transitions()
    make_figures(
        sensitivity,
        v6_summary,
        paired_summary,
        dense,
        transition_summary,
    )
    provenance = write_provenance(inventory, snapshot, smoke, env_rows)
    write_manifest(provenance)
    write_qa(v6_summary, paired_payload, transition_payload)
    write_merged_manuscript_copy()
    write_claim_evidence_map(provenance)
    run_automated_assertions(inventory)
    write_json(
        STATS_DIR / "analysis_overview.json",
        finite_or_none(
            {
                "run_id": RUN_ID,
                "v6": v6_summary,
                "v7_paired": paired_payload,
                "v7_protocol_transitions": transition_protocol_summary.to_dict(
                    orient="records"
                ),
                "v7_dense": dense_payload,
                "v7_transitions": transition_payload,
            }
        ),
    )
    write_artifact_index()
    print(f"Completed offline revalidation: {RUN_DIR}")
    print("Overall status: BLOCKED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
