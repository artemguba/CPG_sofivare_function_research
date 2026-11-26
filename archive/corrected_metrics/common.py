"""Shared paths, style, metrics and I/O for the additional-analysis package."""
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
from scipy.signal import butter, find_peaks, sosfiltfilt

from experiment.config import DT, PROJECT_ROOT

CONFIRM_RUN_ID = "20260830_191000_b6e22e42d245"
CONFIRM_ROOT = PROJECT_ROOT / "article1_revalidation" / CONFIRM_RUN_ID
PACKAGE_ROOT = PROJECT_ROOT / "article1_additional_analysis"

I_MIN = 0.0
I_MAX = 20.0
PRIMARY_M = 0.70
NOISE_PERCENT = 0.05
SUCCESS_HOLD_MS = 500.0
M_DYN_WINDOW_MS = 2000.0
M_DYN_STEP_MS = 100.0
N_JOBS_DEFAULT = max(1, min(18, (os.cpu_count() or 8) - 2))

HISTGB_PATH = PROJECT_ROOT / "output" / "models" / "histgb_dc_labeled.joblib"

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
    "outside": OKABE_ITO["gray"],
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
    log_path = run_dir / "run_log.txt"
    with log_path.open("a", encoding="utf-8") as handle:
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
    run_id = f"{stamp}_{tag}"
    root = PACKAGE_ROOT / run_id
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
    ):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def resolve_run_dir(run_id: str | None = None) -> Path:
    if run_id:
        path = PACKAGE_ROOT / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path
    env = os.environ.get("ARTICLE1_ADDITIONAL_RUN_DIR")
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
    import sklearn

    env = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "sklearn": sklearn.__version__,
        "joblib_n_jobs_default": N_JOBS_DEFAULT,
        "cwd": str(Path.cwd()),
        "histgb_path": str(HISTGB_PATH),
        "histgb_sha256": sha256_file(HISTGB_PATH) if HISTGB_PATH.is_file() else None,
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
            "lines.markersize": 4.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.grid": False,
            "image.cmap": "viridis",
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


def bootstrap_ci(x: np.ndarray, n_boot: int = 10000, seed: int = 20260924) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (float("nan"), float("nan"))
    means = [float(np.mean(rng.choice(x, size=x.size, replace=True))) for _ in range(n_boot)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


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


def burst_metrics(
    t_ms: np.ndarray,
    f_flex: np.ndarray,
    f_ext: np.ndarray,
    *,
    prominence_fraction: float = 0.15,
    min_peak_distance_ms: float = 100.0,
    duty_fraction: float = 0.25,
) -> dict[str, float]:
    """Direct rhythm metrics from smoothed muscle force (not HistGB)."""
    t_ms = np.asarray(t_ms, dtype=float)
    f_flex = np.asarray(f_flex, dtype=float)
    f_ext = np.asarray(f_ext, dtype=float)
    if len(t_ms) < 20:
        return {}
    dt_ms = float(np.median(np.diff(t_ms)))
    fs = 1000.0 / dt_ms

    def _smooth(sig: np.ndarray) -> np.ndarray:
        if len(sig) < 30:
            return sig.copy()
        cutoff = min(20.0, 0.4 * fs)
        sos = butter(4, cutoff / (fs / 2.0), btype="low", output="sos")
        return sosfiltfilt(sos, sig)

    out: dict[str, float] = {}
    for name, sig in (("flex", f_flex), ("ext", f_ext)):
        smooth = _smooth(sig)
        q05, q95 = np.percentile(smooth, [5.0, 95.0])
        amp = float(q95 - q05)
        if sig.size < 20 or amp < 1e-8:
            out[f"freq_{name}_hz"] = 0.0
            out[f"cv_isi_{name}"] = float("nan")
            out[f"duty_{name}"] = 0.0
            out[f"n_bursts_{name}"] = 0.0
            out[f"amp_{name}"] = amp
            continue
        prom = float(prominence_fraction) * amp
        distance = max(1, int(round(min_peak_distance_ms / dt_ms)))
        peaks, _ = find_peaks(smooth, prominence=prom, distance=distance)
        out[f"n_bursts_{name}"] = float(len(peaks))
        out[f"amp_{name}"] = amp
        if len(peaks) >= 2:
            isi = np.diff(t_ms[peaks]) / 1000.0
            isi = isi[isi > 0]
            out[f"freq_{name}_hz"] = float(1.0 / np.mean(isi)) if isi.size else 0.0
            out[f"cv_isi_{name}"] = float(np.std(isi) / np.mean(isi)) if isi.size >= 2 else float("nan")
        else:
            out[f"freq_{name}_hz"] = 0.0
            out[f"cv_isi_{name}"] = float("nan")
        thr = float(q05 + duty_fraction * amp)
        out[f"duty_{name}"] = float(np.mean(smooth >= thr))
    out["freq_mean_hz"] = float(np.nanmean([out["freq_flex_hz"], out["freq_ext_hz"]]))
    out["cv_isi_mean"] = float(np.nanmean([out["cv_isi_flex"], out["cv_isi_ext"]]))
    out["duty_mean"] = float(np.nanmean([out["duty_flex"], out["duty_ext"]]))
    out["amp_balance"] = float(
        1.0 - abs(out["amp_flex"] - out["amp_ext"]) / max(out["amp_flex"] + out["amp_ext"], 1e-12)
    )
    sf = _smooth(f_flex)
    se = _smooth(f_ext)
    out["phase_peaks_abs_from_180"] = _peak_phase_abs_from_180(
        t_ms,
        sf,
        se,
        prominence_fraction=prominence_fraction,
        min_peak_distance_ms=min_peak_distance_ms,
    )
    from experiment.metrics import phase_lag_hilbert_deg, plv_hilbert

    out["plv_muscle_direct"] = plv_hilbert(sf, se, fs)
    phase = phase_lag_hilbert_deg(sf, se, fs)
    out["phase_muscle_hilbert_deg"] = phase
    out["phase_hilbert_abs_from_180"] = (
        abs((phase - 180.0 + 180.0) % 360.0 - 180.0) if np.isfinite(phase) else float("nan")
    )

    def _norm(sig: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(sig, [5.0, 95.0])
        if hi - lo < 1e-8:
            return np.zeros_like(sig)
        return np.clip((sig - lo) / (hi - lo), 0.0, 1.0)

    nf, ne = _norm(sf), _norm(se)
    denom = float(np.mean(np.maximum(nf, ne)))
    out["coactivation_index"] = (
        float(np.mean(np.minimum(nf, ne)) / denom) if denom > 1e-12 else float("nan")
    )
    out["alternation_index"] = (
        float(1.0 - out["coactivation_index"])
        if np.isfinite(out["coactivation_index"])
        else float("nan")
    )
    return out


def _peak_phase_abs_from_180(
    t_ms: np.ndarray,
    f_flex: np.ndarray,
    f_ext: np.ndarray,
    *,
    prominence_fraction: float = 0.15,
    min_peak_distance_ms: float = 100.0,
) -> float:
    amp_f = float(np.ptp(f_flex)) if f_flex.size else 0.0
    amp_e = float(np.ptp(f_ext)) if f_ext.size else 0.0
    if amp_f < 1e-9 or amp_e < 1e-9:
        return float("nan")
    dt_ms = float(np.median(np.diff(t_ms)))
    dist = max(1, int(round(min_peak_distance_ms / dt_ms)))
    pf, _ = find_peaks(f_flex, prominence=prominence_fraction * amp_f, distance=dist)
    pe, _ = find_peaks(f_ext, prominence=prominence_fraction * amp_e, distance=dist)
    if len(pf) < 2 or len(pe) < 2:
        return float("nan")
    period = float(np.median(np.diff(t_ms[pf])))
    if period <= 0:
        return float("nan")
    lags = []
    for tf in t_ms[pf]:
        te = t_ms[pe][np.argmin(np.abs(t_ms[pe] - tf))]
        lag = (te - tf + period / 2.0) % period - period / 2.0
        lags.append(abs(lag / period) * 360.0)
    if not lags:
        return float("nan")
    phi = float(np.median(lags))
    return float(abs(phi - 180.0))


def t_settle_ms(
    t_center: np.ndarray,
    m_dyn: np.ndarray,
    t_switch: float,
    m_th: float = PRIMARY_M,
    hold_ms: float = SUCCESS_HOLD_MS,
    t_end: float | None = None,
) -> tuple[float, int]:
    """First time after t_switch when M stays >= m_th for hold_ms. Censored if never."""
    t_center = np.asarray(t_center, dtype=float)
    m_dyn = np.asarray(m_dyn, dtype=float)
    if t_end is None:
        t_end = float(t_center[-1]) if t_center.size else t_switch
    mask = t_center >= t_switch
    t = t_center[mask]
    m = m_dyn[mask]
    if t.size == 0:
        return float(t_end - t_switch), 1
    above = np.isfinite(m) & (m >= m_th)
    run = 0.0
    last_t = float(t[0])
    for ti, ok in zip(t, above):
        dt = float(ti - last_t)
        last_t = float(ti)
        if ok:
            run += dt
            if run >= hold_ms:
                return float(ti - t_switch), 0
        else:
            run = 0.0
    return float(t_end - t_switch), 1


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
    """Resume-safe Parallel writer. Worker `fn` must be importable at module level."""
    path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple] = set()
    if path.exists() and path.stat().st_size > 0:
        prev = pd.read_csv(path)
        if not prev.empty and all(c in prev.columns for c in key_cols):
            done = {_norm_key(row) for row in prev[list(key_cols)].itertuples(index=False, name=None)}

    remaining = []
    for job in jobs:
        if _norm_key(job) not in done:
            remaining.append(job)

    for i in range(0, len(remaining), chunk):
        batch = remaining[i : i + chunk]
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(fn)(*job) for job in batch)
        new_df = pd.DataFrame(rows)
        if path.exists() and path.stat().st_size > 0:
            new_df = pd.concat([pd.read_csv(path), new_df], ignore_index=True)
        new_df.to_csv(path, index=False)
        print(f"wrote {path.name}: {len(new_df)} rows (+{len(batch)})", flush=True)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def load_l2(run_dir: Path | None = None) -> pd.DataFrame:
    if run_dir is not None:
        corrected = Path(run_dir) / "processed" / "L2_data.csv"
        if corrected.is_file():
            return pd.read_csv(corrected)
    return pd.read_csv(CONFIRM_ROOT / "processed" / "L2_data.csv")


def load_l2_per_seed() -> pd.DataFrame:
    return pd.read_csv(CONFIRM_ROOT / "raw" / "v6_dc_0_20" / "L2_per_seed.csv")


def load_longrun(run_dir: Path | None = None) -> pd.DataFrame:
    if run_dir is not None:
        corrected = Path(run_dir) / "processed" / "longrun_classified.csv"
        if corrected.is_file():
            return pd.read_csv(corrected)
    return pd.read_csv(CONFIRM_ROOT / "raw" / "v6_longrun" / "long_run_per_seed.csv")


def classify_l2_points(l2: pd.DataFrame, m_th: float = PRIMARY_M) -> pd.DataFrame:
    df = l2.copy()
    work = df[df["M_mean"] >= m_th]
    cx = float(work["i_flex"].mean()) if len(work) else 14.23
    cy = float(work["i_ext"].mean()) if len(work) else 14.11
    coords = {(round(float(r.i_flex), 2), round(float(r.i_ext), 2)): float(r.M_mean) for r in df.itertuples()}
    step = 0.5
    neigh = [(-step, 0), (step, 0), (0, -step), (0, step)]
    labels = []
    dists = []
    n_ok = []
    for r in df.itertuples():
        key = (round(float(r.i_flex), 2), round(float(r.i_ext), 2))
        d = float(np.hypot(r.i_flex - cx, r.i_ext - cy))
        dists.append(d)
        ok = 0
        for dx, dy in neigh:
            nb = (round(key[0] + dx, 2), round(key[1] + dy, 2))
            if coords.get(nb, -1.0) >= m_th:
                ok += 1
        n_ok.append(ok)
        m = float(r.M_mean)
        if m >= m_th and d <= 2.0:
            labels.append("center")
        elif m >= m_th and ok == 4:
            labels.append("interior")
        elif m >= m_th:
            labels.append("boundary")
        elif m >= 0.50:
            labels.append("near_boundary")
        else:
            labels.append("exterior")
    df["region_class"] = labels
    df["dist_to_center"] = dists
    df["n_work_neighbors4"] = n_ok
    df["center_i_flex"] = cx
    df["center_i_ext"] = cy
    return df


def assert_in_domain(i_flex: float, i_ext: float) -> None:
    if not (I_MIN <= i_flex <= I_MAX and I_MIN <= i_ext <= I_MAX):
        raise ValueError(f"current outside 0–20 pA: {i_flex}, {i_ext}")


def downsample_1ms(t_ms: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    stride = max(1, int(round(1.0 / DT)))
    return (np.asarray(t_ms)[::stride],) + tuple(np.asarray(a)[::stride] for a in arrays)
