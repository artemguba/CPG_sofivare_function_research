"""Protocol points derived from the new muscle map by the frozen rules of plan §7/§9 (no hardcoded points)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import P_NOMINAL, read_json, write_json


def _nearest(df: pd.DataFrame, x: float, y: float) -> pd.Series:
    return df.iloc[int(np.argmin(np.hypot(df["i_flex"].to_numpy() - x, df["i_ext"].to_numpy() - y)))]


def derive(run: Path) -> dict:
    path = run / "06_statistics" / "protocol_points.json"
    if path.exists():
        return read_json(path)
    a = pd.read_csv(run / "05_processed" / "map_muscle.csv")
    d = pd.read_csv(run / "05_processed" / "diagonal_onset.csv")
    nom = a[a["nominal"] == 1]
    cx, cy = float(nom["i_flex"].mean()), float(nom["i_ext"].mean())
    centre = a[a["center"] == 1].iloc[0]
    interior = _nearest(a[a["region_class"] == "interior"], cx, cy)
    bnd_nom = a[(a["region_class"] == "boundary") & (a["nominal"] == 1)]
    boundary = _nearest(bnd_nom, cx, cy)
    ext = a[a["region_class"] == "exterior"]
    exterior = _nearest(ext[ext["i_flex"] == ext["i_ext"]], 4.0, 4.0)
    dd = d[(d["p"] >= 0.2) & (d["p"] <= 0.8)].assign(dist=lambda x: (x["p"] - 0.5).abs()).sort_values(["dist", "i_flex"])
    diag_targets = dd.head(2)
    off = a[(a["p"] >= 0.2) & (a["p"] <= 0.8) & (a["i_flex"] != a["i_ext"])].assign(dist=lambda x: (x["p"] - 0.5).abs()).sort_values(["dist", "i_flex"]).iloc[0]

    def pt(r, role):
        return {"role": role, "i_flex": float(r["i_flex"]), "i_ext": float(r["i_ext"]), "p": float(r["p"]), "n": int(r["n_runs"]),
                "ci_low": float(r["ci_low"]), "class": str(r.get("region_class", "diagonal"))}

    out = {
        "rules": {
            "centre": "строгое ядро, максимум расстояния до ближайшей неноминальной точки (план §7)",
            "interior": "точка класса interior, ближайшая к центроиду номинальной области",
            "boundary": "граничная номинальная точка, ближайшая к центроиду номинальной области",
            "exterior": "внешняя точка на диагонали, ближайшая к (4,4) пА",
            "strategy_targets": "2 точки тонкой диагонали с P ∈ [0,2; 0,8], ближайшие к 0,5 + 1 внедиагональная граничная точка карты с P ∈ [0,2; 0,8], ближайшая к 0,5; старт = цель − 2 пА",
        },
        "nominal_centroid": [cx, cy],
        "centre": pt(centre, "centre"),
        "interior": pt(interior, "interior"),
        "boundary": pt(boundary, "boundary"),
        "exterior": pt(exterior, "exterior"),
        "strategy_targets": [pt(r, "diag_target") for _, r in diag_targets.iterrows()] + [pt(off, "offdiag_target")],
    }
    write_json(path, out)
    return out
