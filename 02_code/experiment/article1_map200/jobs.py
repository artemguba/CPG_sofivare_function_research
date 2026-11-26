"""One simulation: requested vs applied current, muscle scores, 250 Hz traces."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from experiment.article1_map200.common import (
    CLIP_CMD_TOL,
    I_APPLY_MAX,
    I_APPLY_MIN,
    REC_SCORE_MS,
    jd_from_currents,
)
from experiment.article1_g_ext.scoring import downsample_forces, numeric_fail_row
from experiment.article1_map200.scoring import score_map200
from experiment.article1_muscle.model import static


def save_trace(run: Path, stage: str, i_f: float, i_e: float, seed: int, rec: dict) -> str:
    path = run / "traces" / stage / f"I{i_f:g}_{i_e:g}_seed{seed}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        d = downsample_forces(rec)
        np.savez_compressed(path, t_ms=d["t_ms"], F_flex=d["F_flex"], F_ext=d["F_ext"])
    return str(path.as_posix())


def _clip_flags(cmd: float, applied: float, i_min: float, i_max: float) -> tuple[int, str]:
    if cmd > i_max + 1e-9 or cmd < i_min - 1e-9:
        return 1, "cmd_outside_driver"
    if np.isfinite(applied) and abs(applied - cmd) > max(CLIP_CMD_TOL, 0.02 * max(abs(cmd), 1.0)):
        if abs(applied - i_max) < abs(applied - cmd):
            return 1, "applied_near_i_max"
        return 1, "applied_mismatch"
    return 0, ""


def job(stage: str, i_f: float, i_e: float, seed: int, dt: float, duration: float, run_s: str, save_tr: int) -> dict:
    run = Path(run_s)
    j, di = jd_from_currents(i_f, i_e)
    base = {
        "stage": stage, "source": stage, "i_flex": i_f, "i_ext": i_e, "J": j, "dI": di,
        "i_flex_cmd": i_f, "i_ext_cmd": i_e,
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
            return {**base, **numeric_fail_row(), "trace": "", "i_applied_flex": np.nan, "i_applied_ext": np.nan,
                    "clipped_flex": 1, "clipped_ext": 1, "clip_reason": "numeric_fail"}
        app_f = float(np.median(rec["I_flex"])) if "I_flex" in rec else float("nan")
        app_e = float(np.median(rec["I_ext"])) if "I_ext" in rec else float("nan")
        cf, rf = _clip_flags(i_f, app_f, I_APPLY_MIN, I_APPLY_MAX)
        ce, re = _clip_flags(i_e, app_e, I_APPLY_MIN, I_APPLY_MAX)
        sc = score_map200(rec)
        tr = save_trace(run, stage, i_f, i_e, seed, rec) if save_tr else ""
        return {
            **base, **sc, "trace": tr,
            "i_applied_flex": app_f, "i_applied_ext": app_e,
            "clipped_flex": cf, "clipped_ext": ce,
            "clip_reason": ";".join(x for x in (rf, re) if x),
        }
    except Exception as exc:
        return {**base, **numeric_fail_row(), "trace": "", "i_applied_flex": np.nan, "i_applied_ext": np.nan,
                "clipped_flex": 1, "clipped_ext": 1, "fail_reasons": f"numeric_fail:{type(exc).__name__}",
                "clip_reason": type(exc).__name__}
