"""Event definitions of the frozen plan §5 on sliding-window muscle labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import STABLE_MS, WIN_MS, WIN_STEP_MS

N_STABLE = int(round((STABLE_MS - WIN_MS) / WIN_STEP_MS)) + 1


def _first_run(x: np.ndarray, value: int, n: int, start: int = 0) -> int | None:
    c = 0
    for i in range(start, x.size):
        c = c + 1 if x[i] == value else 0
        if c >= n:
            return i
    return None


def detect_events(w: pd.DataFrame, t_ref_ms: float) -> dict:
    """Times are measured from ``t_ref_ms`` (switch / final current reached) to the end of the deciding window."""
    nan = float("nan")
    out = {"n_windows": 0, "t_first_ms": nan, "t_stable_ms": nan, "t_loss_ms": nan, "t_relapse_ms": nan, "t_first_off_ms": nan,
           "end_working": np.nan, "frac_working": nan, "n_dropouts_after_stable": 0, "established": 0, "relapse": 0, "lost": 0,
           "horizon_ms": nan}
    if w is None or len(w) == 0:
        return out
    w = w.sort_values("t_start_ms")
    x = w["muscle_working"].to_numpy(dtype=int)
    te = w["t_end_ms"].to_numpy(dtype=float) - t_ref_ms
    out.update({"n_windows": int(x.size), "end_working": int(x[-1]), "frac_working": float(x.mean()), "horizon_ms": float(te[-1])})
    on = np.flatnonzero(x == 1)
    if on.size:
        out["t_first_ms"] = float(te[on[0]])
    off = np.flatnonzero(x == 0)
    if off.size:
        out["t_first_off_ms"] = float(te[off[0]])
    i_st = _first_run(x, 1, N_STABLE)
    if i_st is not None:
        out["t_stable_ms"] = float(te[i_st])
        out["established"] = 1
        i_rel = _first_run(x, 0, N_STABLE, start=i_st + 1)
        if i_rel is not None:
            out["t_relapse_ms"] = float(te[i_rel])
            out["relapse"] = 1
        tail = x[i_st + 1 :] if i_rel is None else x[i_st + 1 : i_rel - N_STABLE + 1]
        out["n_dropouts_after_stable"] = int(np.sum(tail == 0))
    i_loss = _first_run(x, 0, N_STABLE)
    if i_loss is not None:
        out["t_loss_ms"] = float(te[i_loss])
        out["lost"] = 1
    return out


def initial_state(static_label: int, w_before: pd.DataFrame) -> str:
    """'work' / 'out' / 'unestablished' from the last 5 s before the switch (plan §5)."""
    if w_before is None or len(w_before) == 0:
        return "unestablished"
    fr = float(w_before["muscle_working"].mean())
    if static_label == 1 and fr >= 0.8:
        return "work"
    if static_label == 0 and fr <= 0.2:
        return "out"
    return "unestablished"
