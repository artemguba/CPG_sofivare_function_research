"""Static and switch jobs; 1 ms force traces; metadata for noise law."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiment.article1_g_ext.scoring import numeric_fail_row
from experiment.article1_g_final.common import (
    I_APPLY_MAX, I_APPLY_MIN, JD_from_IE, REC_SCORE_MS, T_END_MS, T_SWITCH_MS, rel_sigma,
)
from experiment.article1_g_final.scoring import cycles_on_segment, early_raw, score_static_rec
from experiment.article1_muscle.model import simulate, static, step_schedule


def _json_num(o):
    if isinstance(o, (np.floating, np.integer)):
        v = float(o)
        return v if np.isfinite(v) else None
    raise TypeError(type(o))


def save_trace(run: Path, stage: str, name: str, rec: dict) -> str:
    path = run / "traces" / stage / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        np.savez_compressed(path, t_ms=rec["t_ms"], F_flex=rec["F_flex"], F_ext=rec["F_ext"])
    return str(path.as_posix())


def _noise_kw(mode: str, i_f: float, i_e: float, sf: float, se: float) -> dict:
    if mode == "off":
        return {"noise_percent": 0.0}
    if mode == "absolute":
        return {"noise_sigma": (float(sf), float(se))}
    return {}


def job_static(stage, i_f, i_e, seed, dt, duration, run_s, save_tr, noise_mode, sf, se) -> dict:
    run = Path(run_s)
    j, d = JD_from_IE(i_f, i_e)
    if noise_mode == "relative":
        sfa, sea = rel_sigma(i_f, i_e)
    elif noise_mode == "off":
        sfa, sea = 0.0, 0.0
    else:
        sfa, sea = float(sf), float(se)
    base = {
        "stage": stage, "i_flex": i_f, "i_ext": i_e, "J": j, "D": d, "noise_seed": seed,
        "dt_ms": dt, "duration_ms": duration, "score_ms": 5000.0, "warmup_ms": 5000.0,
        "noise_mode": noise_mode, "noise_sigma_flex": sfa, "noise_sigma_ext": sea,
        "i_min": I_APPLY_MIN, "i_max": I_APPLY_MAX, "scheme": "fixed",
    }
    try:
        rec = static(i_f, i_e, seed, duration_ms=duration, dt_ms=dt, scheme="fixed",
                     rec_dt_ms=REC_SCORE_MS, i_min=I_APPLY_MIN, i_max=I_APPLY_MAX,
                     **_noise_kw(noise_mode, i_f, i_e, sfa, sea))
        sc = score_static_rec(rec)
        tr = save_trace(run, stage, f"I{i_f:g}_{i_e:g}_s{seed}_{noise_mode}", rec) if save_tr else ""
        return {**base, **sc, "trace": tr, "numeric_ok": 1}
    except Exception as exc:
        return {**base, **numeric_fail_row(), "trace": "", "numeric_ok": 0, "fail_reasons": f"{type(exc).__name__}"}


def job_switch(pair, i0f, i0e, i1f, i1e, seed, dt, run_s, sham, noise_mode, sf0, se0, sf1, se1, t_sw) -> dict:
    run = Path(run_s)
    if sham:
        i1f, i1e, sf1, se1 = i0f, i0e, sf0, se0
    segs = step_schedule([(0.0, i0f, i0e), (float(t_sw), i1f, i1e)], T_END_MS)
    kw = dict(dt_ms=dt, scheme="fixed", rec_dt_ms=REC_SCORE_MS, i_min=I_APPLY_MIN, i_max=I_APPLY_MAX)
    if noise_mode == "off":
        kw["noise_percent"] = 0.0
    elif noise_mode == "relative":
        pass
    else:
        kw["noise_segments"] = [(0.0, float(sf0), float(se0)), (float(t_sw), float(sf1), float(se1))]
    fail = {
        "pair": pair, "sham": int(sham), "noise_mode": noise_mode, "noise_seed": seed, "dt_ms": dt,
        "i_flex_0": i0f, "i_ext_0": i0e, "i_flex_1": i1f, "i_ext_1": i1e,
        "noise_sigma_flex_0": sf0, "noise_sigma_ext_0": se0, "noise_sigma_flex_1": sf1, "noise_sigma_ext_1": se1,
        "t_switch_ms": t_sw, "duration_ms": T_END_MS, "trace": "", "cycles_path": "", "n_cycles_post": 0, "numeric_ok": 0,
    }
    try:
        rec = simulate(segs, T_END_MS, seed, **kw)
    except Exception as exc:
        return {**fail, "fail_reasons": f"sim:{type(exc).__name__}"}
    try:
        mpre = rec["t_ms"] <= float(t_sw) + 1e-9
        rec_pre = {"t_ms": rec["t_ms"][mpre], "F_flex": rec["F_flex"][mpre], "F_ext": rec["F_ext"][mpre]}
        rec_post = {"t_ms": rec["t_ms"][~mpre], "F_flex": rec["F_flex"][~mpre], "F_ext": rec["F_ext"][~mpre]}
        sc_pre = score_static_rec(rec_pre) if rec_pre["t_ms"].size > 64 else numeric_fail_row()
        sc_post = score_static_rec(rec_post) if rec_post["t_ms"].size > 64 else numeric_fail_row()
        cyc = cycles_on_segment(rec["t_ms"], rec["F_flex"], rec["F_ext"], float(t_sw), T_END_MS, drop_edge=True)
        early = early_raw(rec["t_ms"], rec["F_flex"], rec["F_ext"], float(t_sw))
        name = f"{pair}_s{seed}_{noise_mode}_sham{int(sham)}"
        tr = save_trace(run, "switch", name, rec)
        cyc_path = run / "raw" / "cycles" / f"{name}.json"
        cyc_path.parent.mkdir(parents=True, exist_ok=True)
        cyc_path.write_text(json.dumps(cyc, default=_json_num), encoding="utf-8")
        j0, d0 = JD_from_IE(i0f, i0e)
        j1, d1 = JD_from_IE(i1f, i1e)
        keys = ("atlas_type", "atlas_reason", "C", "freq_hz", "amp_flex", "amp_ext", "cv",
                "phase_error_peaks_deg", "plv_usable", "n_cycles", "pulse_width_flex_ms", "pulse_width_ext_ms")
        return {
            "pair": pair, "sham": int(sham), "noise_mode": noise_mode, "noise_seed": seed, "dt_ms": dt,
            "i_flex_0": i0f, "i_ext_0": i0e, "i_flex_1": i1f, "i_ext_1": i1e, "J0": j0, "D0": d0, "J1": j1, "D1": d1,
            "noise_sigma_flex_0": sf0, "noise_sigma_ext_0": se0, "noise_sigma_flex_1": sf1, "noise_sigma_ext_1": se1,
            "t_switch_ms": t_sw, "duration_ms": T_END_MS, "trace": tr,
            "n_cycles_post": len(cyc), "cycles_path": str(cyc_path.as_posix()),
            **{f"pre_{k}": sc_pre.get(k) for k in keys},
            **{f"post_{k}": sc_post.get(k) for k in keys},
            **early, "numeric_ok": 1,
        }
    except Exception as exc:
        return {**fail, "fail_reasons": f"score:{type(exc).__name__}"}
