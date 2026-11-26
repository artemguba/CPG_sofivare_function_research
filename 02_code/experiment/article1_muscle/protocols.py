"""Shared protocol runner: simulate a schedule, score the pre-switch state and the post-switch events."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import STATIC_SCORE_MS
from experiment.article1_muscle.events import detect_events, initial_state
from experiment.article1_muscle.metrics import segment_windows, static_score
from experiment.article1_muscle.model import Segment, simulate

POST_KEYS = ("freq_hz", "plv", "phase_error_deg", "coactivation", "amp_flex", "amp_ext", "duty")


def run_switch(segs: Sequence[Segment], duration_ms: float, seed: int, dt: float, t_pre_end: float | None, t_eval: float, extra_segments: Sequence[tuple[float, float]] = (),
               ic_id: int | None = None, keep_trace: bool = False, **sim_kw) -> dict:
    """``t_pre_end``: switch time (pre-state scored on the 5 s before); ``t_eval``: start of the post-switch filter segment
    (= switch time, or the moment the final current is reached)."""
    r = simulate(segs, duration_ms, seed, dt_ms=dt, scheme="fixed", ic_id=ic_id, **sim_kw)
    out: dict = {"noise_seed": seed}
    if t_pre_end is not None:
        pre = static_score(r, score_ms=STATIC_SCORE_MS, t_end_ms=t_pre_end)
        wpre = pd.DataFrame(segment_windows(r, 0.0, t_pre_end))
        wpre = wpre[wpre["t_start_ms"] >= t_pre_end - STATIC_SCORE_MS] if len(wpre) else wpre
        out.update({"pre_static_working": int(pre["muscle_working"]), "pre_frac_windows": float(wpre["muscle_working"].mean()) if len(wpre) else np.nan,
                    "initial_state": initial_state(int(pre["muscle_working"]), wpre)})
    w = pd.DataFrame(segment_windows(r, t_eval, duration_ms))
    ev = detect_events(w, t_eval)
    out.update(ev)
    end = static_score(r, score_ms=STATIC_SCORE_MS)
    out["end_static_working"] = int(end["muscle_working"])
    for k in POST_KEYS:
        out[f"end_{k}"] = end[k]
    for i, (a, b) in enumerate(extra_segments):
        s = static_score(r, score_ms=b - a, t_end_ms=b)
        out[f"seg{i}_working"] = int(s["muscle_working"])
        for k in POST_KEYS:
            out[f"seg{i}_{k}"] = s[k]
    if keep_trace:
        out["_trace"] = r
        out["_windows"] = w
    return out
