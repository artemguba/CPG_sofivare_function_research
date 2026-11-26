"""Shared constants, I/O and statistics. Values are frozen in analysis_plan_muscle_frozen.md."""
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PROJECT_ROOT / "article1_muscle_revision"
PLAN_PATH = Path(__file__).resolve().parent / "analysis_plan_muscle_frozen.md"
ARCHIVE_RUN = PROJECT_ROOT / "article1_final_revision" / "20261002_215720_b6e22e42d245"
ARCHIVE_ZIP = PROJECT_ROOT / "article1_final_revision" / "20261002_215720_b6e22e42d245.zip"

I_MIN, I_MAX = 0.0, 20.0
DT_REF_MS = 0.1
NOISE_PERCENT = 0.05
STATIC_MS = 10_000.0
STATIC_SCORE_MS = 5_000.0
EDGE_MS = 400.0
FS_PHASE_HZ = 250.0
BAND_HZ = (1.0, 10.0)
WIN_MS = 2_000.0
WIN_STEP_MS = 250.0
STABLE_MS = 3_000.0

AMP_MIN = 0.10
THRESHOLDS = {
    "plv": 0.70,
    "phase_error_deg": 30.0,
    "coactivation_max": 0.25,
    "cv_max": 0.40,
    "n_cycles_static": 5,
    "n_cycles_window": 4,
}
SENSITIVITY = {
    "plv": (0.60, 0.70, 0.80),
    "phase_error_deg": (20.0, 30.0, 40.0),
    "coactivation_max": (0.20, 0.25, 0.30),
}
PRACTICAL = {
    "freq_hz": 0.15,
    "plv": 0.10,
    "phase_error_deg": 8.0,
    "coactivation": 0.05,
    "amp_rel": 0.10,
    "p": 0.10,
    "switch_current_pA": 0.50,
    "strategy_p": 0.15,
}
P_NOMINAL = 0.80
N_JOBS_DEFAULT = max(1, min(18, (os.cpu_count() or 8) - 2))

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
FLEX_COLOR = OKABE_ITO["blue"]
EXT_COLOR = OKABE_ITO["vermillion"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _clean(o: Any) -> Any:
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), ensure_ascii=False, indent=2, default=_default), encoding="utf-8")


def read_json(path: Path) -> dict:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def append_log(run_dir: Path, message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    stream = sys.stdout
    enc = getattr(stream, "encoding", None) or "utf-8"
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        buf = getattr(stream, "buffer", None)
        if buf is not None:
            buf.write((line + "\n").encode(enc, errors="replace"))
            buf.flush()
        else:
            print(line.encode(enc, errors="replace").decode(enc, errors="replace"), flush=True)
    with (Path(run_dir) / "run_log.txt").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def log_deviation(run_dir: Path, reason: str) -> None:
    path = Path(run_dir) / "01_frozen_plan" / "deviations_log.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("# Deviations from the frozen muscle analysis plan\n\n", encoding="utf-8")
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"- {stamp}: {reason}\n")


def git_state() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL)
        return {"commit": commit, "dirty": bool(status.strip()), "n_dirty_entries": len(status.strip().splitlines())}
    except Exception:
        return {"commit": None, "dirty": None, "n_dirty_entries": None}


SUBDIRS = (
    "00_input_audit",
    "01_frozen_plan",
    "02_code",
    "03_tests",
    "04_numerics",
    "05_processed",
    "06_statistics",
    "07_figure_source_data",
    "08_figures_main/pdf",
    "08_figures_main/svg",
    "08_figures_main/png",
    "09_figures_supplement/pdf",
    "09_figures_supplement/svg",
    "09_figures_supplement/png",
    "10_manuscript",
    "11_reproducibility",
    "12_qa",
    "raw",
    "traces",
)


def make_run_dir(tag: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = PACKAGE_ROOT / f"{stamp}_{(tag or 'nogit')[:12]}"
    for name in SUBDIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def ensure_dirs(run_dir: Path) -> None:
    for name in SUBDIRS:
        (Path(run_dir) / name).mkdir(parents=True, exist_ok=True)


def environment(run_dir: Path) -> dict[str, Any]:
    import matplotlib
    import scipy

    try:
        import numba

        numba_v = numba.__version__
    except Exception:
        numba_v = None
    env = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "numba": numba_v,
        "joblib_n_jobs_default": N_JOBS_DEFAULT,
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(Path(run_dir) / "11_reproducibility" / "environment.json", env)
    return env


def norm_key(row: Iterable) -> tuple:
    out = []
    for v in row:
        if isinstance(v, (float, np.floating)):
            out.append(round(float(v), 5))
        elif isinstance(v, (int, np.integer)):
            out.append(int(v))
        else:
            out.append(str(v))
    return tuple(out)


def incremental_jobs(
    jobs: list[tuple],
    fn: Callable,
    path: Path,
    n_jobs: int,
    key_cols: tuple[str, ...],
    chunk: int = 72,
    key_pos: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Resume-safe parallel map; rows are appended to ``path`` in chunks.

    ``key_pos``: positions in each job tuple holding the values of ``key_cols`` (default: the tuple prefix).
    """
    pos = tuple(range(len(key_cols))) if key_pos is None else tuple(key_pos)
    if len(pos) != len(key_cols):
        raise ValueError("key_pos must match key_cols")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple] = set()
    if path.exists() and path.stat().st_size > 0:
        prev = pd.read_csv(path, low_memory=False)
        if not prev.empty and all(c in prev.columns for c in key_cols):
            done = {norm_key(r) for r in prev[list(key_cols)].itertuples(index=False, name=None)}
    remaining = [j for j in jobs if norm_key(tuple(j[p] for p in pos)) not in done]
    for i in range(0, len(remaining), chunk):
        batch = remaining[i : i + chunk]
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(fn)(*job) for job in batch)
        new_df = pd.DataFrame(rows)
        header = not (path.exists() and path.stat().st_size > 0)
        if not header:
            old_cols = pd.read_csv(path, nrows=0).columns.tolist()
            if old_cols != new_df.columns.tolist():
                merged = pd.concat([pd.read_csv(path, low_memory=False), new_df], ignore_index=True)
                merged.to_csv(path, index=False)
                print(f"{path.name}: {len(merged)} rows (+{len(batch)})", flush=True)
                continue
        new_df.to_csv(path, mode="a", header=header, index=False)
        print(f"{path.name}: +{len(batch)} ({i + len(batch)}/{len(remaining)})", flush=True)
    if not path.exists():
        return pd.DataFrame()
    out = pd.read_csv(path, low_memory=False)
    dup = out.duplicated(subset=list(key_cols))
    if dup.any():
        raise RuntimeError(f"{path.name}: {int(dup.sum())} duplicated keys")
    return out


def production_dt(run_dir: Path) -> float:
    """Step chosen by the pre-registered convergence rule (s02); raises if the rule blocked."""
    d = read_json(Path(run_dir) / "06_statistics" / "dt_choice.json")
    if not d or d.get("blocked") or d.get("chosen_dt_ms") is None:
        raise RuntimeError("dt convergence rule did not select a production step; strong conclusions are blocked")
    return float(d["chosen_dt_ms"])


def md_table(df: pd.DataFrame, fmt: str = ".4g") -> str:
    def cell(v: Any) -> str:
        if isinstance(v, (float, np.floating)):
            return "NaN" if not np.isfinite(v) else format(float(v), fmt)
        return str(v)

    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join(lines)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference of independent proportions p1 - p2 with Newcombe hybrid-score 95% CI."""
    if n1 <= 0 or n2 <= 0:
        return float("nan"), float("nan"), float("nan")
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_ci(k1, n1)
    l2, u2 = wilson_ci(k2, n2)
    d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def bootstrap_median_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 4000, seed: int = 7) -> tuple[float, float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    da = np.median(a[rng.integers(0, a.size, (n_boot, a.size))], axis=1)
    db = np.median(b[rng.integers(0, b.size, (n_boot, b.size))], axis=1)
    d = da - db
    return float(np.median(a) - np.median(b)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray([v if v is not None and np.isfinite(v) else np.nan for v in pvals], dtype=float)
    n = int(np.sum(np.isfinite(p)))
    adj = np.full(p.shape, np.nan)
    order = [i for i in np.argsort(np.where(np.isfinite(p), p, np.inf)) if np.isfinite(p[i])]
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, p[idx] * (n - rank)))
        adj[idx] = running
    return adj.tolist()


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Exact two-sided McNemar on paired binary outcomes a (strategy) vs b (control)."""
    from scipy.stats import binomtest

    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    m = n10 + n01
    p = 1.0 if m == 0 else float(binomtest(n10, m, 0.5).pvalue)
    return {"n10": n10, "n01": n01, "p": p}


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 5000, seed: int = 12345) -> tuple[float, float, float]:
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def newcombe_paired_diff_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Paired risk difference p_a - p_b with a bootstrap percentile CI over pairs."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return paired_bootstrap_ci(a - b)


def apply_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def mm(w: float, h: float) -> tuple[float, float]:
    return w / 25.4, h / 25.4


def panel(ax, letter: str) -> None:
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def save_fig(fig, run_dir: Path, stem: str, supplement: bool = False) -> None:
    root = "09_figures_supplement" if supplement else "08_figures_main"
    errors = []
    for ext in ("pdf", "svg", "png"):
        out = Path(run_dir) / root / ext
        out.mkdir(parents=True, exist_ok=True)
        dest = out / f"{stem}.{ext}"
        try:
            fig.savefig(dest, dpi=600 if ext == "png" else None, bbox_inches="tight", facecolor="white")
        except Exception as exc:
            errors.append(f"{dest.name}: {exc!r}")
    if errors:
        raise RuntimeError("savefig failed: " + "; ".join(errors))
