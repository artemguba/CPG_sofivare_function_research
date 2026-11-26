"""Shared paths, I/O and style for the direct-metric Article 1 package."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiment.config import DT, PROJECT_ROOT

PACKAGE_ROOT = PROJECT_ROOT / "article1_direct_analysis"
I_MIN = 0.0
I_MAX = 20.0
NOISE_PERCENT = 0.05
STATIC_DURATION_MS = 10_000.0
STATIC_TRANSIENT_MS = 5_000.0
ANALYSIS_MS = 5_000.0
LONG_DURATION_MS = 60_000.0
WINDOW_MS = 5_000.0
WINDOW_STEP_MS = 500.0
SUCCESS_HOLD_MS = 500.0
N_JOBS_DEFAULT = max(1, min(18, (os.cpu_count() or 8) - 2))
N_SEEDS_MAP = 10
N_SEEDS_BOUNDARY = 20
N_CYCLES_MIN = 5

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#7F7F7F",
}
CLASS_COLORS = {
    "center": OKABE_ITO["blue"],
    "interior": OKABE_ITO["green"],
    "boundary": OKABE_ITO["orange"],
    "near_boundary": OKABE_ITO["vermillion"],
    "exterior": OKABE_ITO["gray"],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def append_log(run_dir: Path, message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    print(line, flush=True)
    with (run_dir / "run_log.txt").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def git_commit() -> tuple[str | None, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return commit, dirty
    except Exception:
        return None, False


def make_run_dir(commit: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = (commit or "nogit")[:12]
    root = PACKAGE_ROOT / f"{stamp}_{tag}"
    for name in (
        "processed",
        "stats",
        "figure_source_data",
        "figures/pdf",
        "figures/svg",
        "figures/png",
        "scripts",
        "raw",
        "qa",
        "traces",
        "traces/mismatch",
        "traces/transitions",
        "traces/hysteresis",
        "traces/examples",
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def resolve_run_dir(run_id: str | None = None) -> Path:
    if run_id:
        path = PACKAGE_ROOT / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path
    env = os.environ.get("ARTICLE1_DIRECT_RUN_DIR")
    if env:
        path = Path(env)
        path.mkdir(parents=True, exist_ok=True)
        return path
    existing = sorted(PACKAGE_ROOT.glob("*_*")) if PACKAGE_ROOT.exists() else []
    dirs = [p for p in existing if p.is_dir() and (p / "manifest.json").exists()]
    if dirs:
        return dirs[-1]
    commit, _ = git_commit()
    return make_run_dir(commit)


def write_environment(run_dir: Path) -> dict[str, Any]:
    import matplotlib
    import scipy

    env = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "joblib_n_jobs_default": N_JOBS_DEFAULT,
        "cwd": str(Path.cwd()),
        "project_root": str(PROJECT_ROOT),
        "dt_ms": DT,
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(run_dir / "environment.json", env)
    return env


def apply_publication_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.85,
            "lines.linewidth": 1.15,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.grid": False,
        }
    )


def mm_to_in(width_mm: float, height_mm: float) -> tuple[float, float]:
    return width_mm / 25.4, height_mm / 25.4


def panel_label(ax, letter: str) -> None:
    ax.text(
        -0.12,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
        ha="left",
        fontfamily="Arial",
        clip_on=False,
    )


def save_figure(fig, run_dir: Path, stem: str) -> None:
    apply_publication_style()
    for ext, folder in (("pdf", "pdf"), ("svg", "svg"), ("png", "png")):
        out = run_dir / "figures" / folder / f"{stem}.{ext}"
        fig.savefig(out, dpi=600 if ext == "png" else 300, bbox_inches="tight", facecolor="white")


def assert_in_domain(i_flex: float, i_ext: float) -> None:
    if not (I_MIN <= i_flex <= I_MAX and I_MIN <= i_ext <= I_MAX):
        raise ValueError(f"current outside 0–20 pA: {i_flex}, {i_ext}")


def _norm_key(row: Iterable) -> tuple:
    out = []
    for v in row:
        if isinstance(v, (float, np.floating)):
            out.append(round(float(v), 4))
        elif isinstance(v, (int, np.integer)):
            out.append(int(v))
        else:
            out.append(v)
    return tuple(out)


def incremental_jobs(
    jobs: list[tuple],
    fn: Callable,
    path: Path,
    n_jobs: int,
    key_cols: tuple[str, ...],
    chunk: int = 16,
) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple] = set()
    if path.exists() and path.stat().st_size > 0:
        prev = pd.read_csv(path)
        if not prev.empty and all(c in prev.columns for c in key_cols):
            done = {_norm_key(row) for row in prev[list(key_cols)].itertuples(index=False, name=None)}
    remaining = [job for job in jobs if _norm_key(job) not in done]
    for i in range(0, len(remaining), chunk):
        batch = remaining[i : i + chunk]
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(fn)(*job) for job in batch)
        new_df = pd.DataFrame(rows)
        if path.exists() and path.stat().st_size > 0:
            new_df = pd.concat([pd.read_csv(path), new_df], ignore_index=True)
        new_df.to_csv(path, index=False)
        print(f"wrote {path.name}: {len(new_df)} rows (+{len(batch)})", flush=True)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def downsample_1ms(t_ms: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    stride = max(1, int(round(1.0 / DT)))
    return (np.asarray(t_ms)[::stride],) + tuple(np.asarray(a)[::stride] for a in arrays)


def save_trace_csv(path: Path, t_ms: np.ndarray, **series: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t_ds, *rest = downsample_1ms(t_ms, *series.values())
    payload = {"t_ms": t_ds}
    for name, arr in zip(series.keys(), rest):
        payload[name] = arr
    pd.DataFrame(payload).to_csv(path, index=False)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def holm(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort([p if np.isfinite(p) else 1.0 for p in pvals])
    adj = [1.0] * n
    running = 0.0
    for rank, idx in enumerate(order):
        if not np.isfinite(pvals[idx]):
            adj[idx] = float("nan")
            continue
        val = min(1.0, float(pvals[idx]) * (n - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


def cluster_bootstrap_mean(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 4000,
    seed: int = 20260930,
) -> tuple[float, float, float]:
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
