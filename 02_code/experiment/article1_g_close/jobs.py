"""Confirmatory job: paired seeds, applied current, traces, extra shape metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from experiment.article1_g_close.common import (
    I_APPLY_MAX,
    I_APPLY_MIN,
    JD_from_IE,
    REC_SCORE_MS,
)
from experiment.article1_g_close.scoring import score_close
from experiment.article1_g_ext.scoring import downsample_forces, numeric_fail_row
from experiment.article1_muscle.model import static


def save_trace(run: Path, stage: str, i_f: float, i_e: float, seed: int, rec: dict) -> str:
    path = run / "traces" / stage / f"I{i_f:g}_{i_e:g}_seed{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        d = downsample_forces(rec)
        np.savez_compressed(path, t_ms=d["t_ms"], F_flex=d["F_flex"], F_ext=d["F_ext"])
    return str(path.as_posix())


def job(stage: str, i_f: float, i_e: float, seed: int, dt: float, duration: float, run_s: str, save_tr: int) -> dict:
    run = Path(run_s)
    j, d = JD_from_IE(i_f, i_e)
    base = {
        "stage": stage, "source": stage, "i_flex": i_f, "i_ext": i_e, "J": j, "D": d, "dI": 2.0 * d,
        "noise_seed": seed, "dt_ms": dt, "duration_ms": duration, "score_ms": min(5_000.0, duration),
        "rec_dt_ms": REC_SCORE_MS, "code": "article1_muscle.model.static+fixed",
        "i_min": I_APPLY_MIN, "i_max": I_APPLY_MAX,
    }
    try:
        rec = static(
            i_f, i_e, seed, duration_ms=duration, dt_ms=dt, scheme="fixed",
            rec_dt_ms=REC_SCORE_MS, i_min=I_APPLY_MIN, i_max=I_APPLY_MAX,
        )
        ff, fe = rec["F_flex"], rec["F_ext"]
        if ff.size < 64 or (not np.isfinite(ff).all()) or (not np.isfinite(fe).all()) or max(np.max(np.abs(ff)), np.max(np.abs(fe))) > 1e6:
            return {**base, **numeric_fail_row(), "trace": "", "numeric_ok": 0}
        sc = score_close(rec)
        tr = save_trace(run, stage, i_f, i_e, seed, rec) if save_tr else ""
        app_f = float(np.median(rec["I_flex"])) if "I_flex" in rec else float("nan")
        app_e = float(np.median(rec["I_ext"])) if "I_ext" in rec else float("nan")
        return {**base, **sc, "trace": tr, "i_applied_flex": app_f, "i_applied_ext": app_e, "numeric_ok": 1}
    except Exception as exc:
        return {**base, **numeric_fail_row(), "trace": "", "numeric_ok": 0, "fail_reasons": f"numeric_fail:{type(exc).__name__}"}
