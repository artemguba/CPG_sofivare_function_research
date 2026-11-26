"""Join F02 dt labels from the check tables, never from 'everything except 38–41'."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import F02_UNCONFIRMED

PASS = {"pass"}
FAIL = {"fail"}


def _isclose(a, b) -> bool:
    try:
        return np.isclose(float(a), float(b))
    except (TypeError, ValueError):
        return False


def load_production_relative_status(run: Path) -> pd.DataFrame:
    """Relative-noise 0.0125 vs 0.00625 status on the diagonal, one row per J."""
    rows = []
    p_new = run / "04_numerics" / "dt_f02_status.csv"
    if p_new.exists():
        d = pd.read_csv(p_new)
        for r in d.to_dict("records"):
            if str(r.get("noise_mode", "relative")) != "relative":
                continue
            rows.append({
                "i_flex": float(r["i_flex"]), "i_ext": float(r["i_ext"]),
                "noise_mode": "relative", "noise_law": "relative_0.05_maxabsI_1_times_sqrt_0.1_over_dt",
                "dt_coarse": float(r.get("dt_coarse", 0.0125)), "dt_fine": float(r.get("dt_fine", 0.00625)),
                "n_coarse": r.get("n_coarse"), "n_fine": r.get("n_fine"),
                "continuous_status": str(r.get("continuous_status", "")),
                "class_share_status": str(r.get("class_share_status", "")),
                "overall": str(r.get("overall", "")),
                "check_source": "dt_f02_status",
            })
    p_old = run / "04_numerics" / "dt_choice.csv"
    if p_old.exists():
        d = pd.read_csv(p_old)
        for r in d.to_dict("records"):
            if str(r.get("noise_mode", "")) != "relative":
                continue
            pair = str(r.get("dt_pair", "0.0125_vs_0.00625"))
            if pair not in ("0.0125_vs_0.00625", "0.0125 vs 0.00625"):
                continue
            if not _isclose(r.get("i_flex"), r.get("i_ext")):
                continue
            j = float(r["i_flex"])
            if any(_isclose(j, x["i_flex"]) for x in rows):
                continue
            rows.append({
                "i_flex": j, "i_ext": float(r["i_ext"]),
                "noise_mode": "relative", "noise_law": "relative_0.05_maxabsI_1_times_sqrt_0.1_over_dt",
                "dt_coarse": 0.0125, "dt_fine": 0.00625,
                "n_coarse": r.get("n_coarse", np.nan), "n_fine": r.get("n_fine", np.nan),
                "continuous_status": str(r.get("continuous_status", "")),
                "class_share_status": str(r.get("class_share_status", "")),
                "overall": str(r.get("overall", "")),
                "check_source": "dt_choice",
            })
    return pd.DataFrame(rows)


def lookup(status: pd.DataFrame, j: float) -> dict:
    if status is None or status.empty:
        return {"overall": "unchecked", "check_source": "", "continuous_status": "unchecked",
                "class_share_status": "unchecked", "dt_confirmed": 0, "mark": "unchecked"}
    hit = status[np.isclose(status.i_flex, j) & np.isclose(status.i_ext, j)]
    if hit.empty:
        return {"overall": "unchecked", "check_source": "", "continuous_status": "unchecked",
                "class_share_status": "unchecked", "dt_confirmed": 0, "mark": "unchecked"}
    r = hit.iloc[0]
    ov = str(r["overall"]).lower()
    if ov in PASS:
        mark, conf = "confirmed", 1
    elif ov in FAIL or ov in ("undefined", "n/a", "na"):
        mark, conf = ("failed" if ov == "fail" else "undefined"), 0
    else:
        mark, conf = "unchecked", 0
    if any(np.isclose(j, u) for u in F02_UNCONFIRMED) and ov not in PASS:
        mark, conf = "failed", 0
    return {
        "overall": ov, "check_source": r.get("check_source", ""),
        "continuous_status": str(r.get("continuous_status", "")),
        "class_share_status": str(r.get("class_share_status", "")),
        "dt_confirmed": conf, "mark": mark,
        "n_coarse": r.get("n_coarse"), "n_fine": r.get("n_fine"),
    }


def consecutive_confirmed_segments(js: list[float]) -> list[list[float]]:
    """Connect only consecutive integer J that are both confirmed. Never span 38–41."""
    xs = sorted({int(round(j)) for j in js})
    segs, cur = [], []
    blocked = {int(u) for u in F02_UNCONFIRMED}
    for j in xs:
        if j in blocked:
            if cur:
                segs.append(cur)
                cur = []
            continue
        if cur and j == cur[-1] + 1 and j not in blocked:
            cur.append(j)
        else:
            if cur:
                segs.append(cur)
            cur = [j]
    if cur:
        segs.append(cur)
    return segs


def segment_id_for(j: float, segs: list[list[float]], mark: str) -> tuple[str, int]:
    ji = int(round(j))
    for i, seg in enumerate(segs):
        if ji in seg and mark == "confirmed":
            return f"dt_confirmed_seg{i}", 1 if len(seg) >= 2 else 0
    if mark == "failed":
        return "dt_failed", 0
    if mark == "undefined":
        return "dt_undefined", 0
    return "dt_unchecked", 0
