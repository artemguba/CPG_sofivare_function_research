"""Sham matching for F05 from switch_protocol.csv (endpoint J, both σ, protocol, metric)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import (
    F05_FORBIDDEN_C0, F05_FORBIDDEN_SHAM, F05_PANELS, F05_SHAM_C0_REGRESSION,
)


def _close(a, b, atol=1e-9) -> bool:
    try:
        return bool(np.isclose(float(a), float(b), atol=atol, equal_nan=False))
    except (TypeError, ValueError):
        return False


def match_sham_row(proto: pd.DataFrame, switch_pair: str) -> dict:
    """Join sham on endpoint (J_F,J_E), both σ components, and sham intervention."""
    hit = proto[proto.pair.astype(str) == str(switch_pair)]
    out = {
        "switch_pair": switch_pair,
        "sham_pair": None,
        "available": False,
        "reason": "",
        "i_flex_1": np.nan, "i_ext_1": np.nan,
        "sigma_flex_1": np.nan, "sigma_ext_1": np.nan,
        "protocol": "",
    }
    if hit.empty:
        out["reason"] = "switch pair not in switch_protocol.csv"
        return out
    sw = hit.iloc[0]
    jf, je = sw.get("i_flex_1"), sw.get("i_ext_1")
    sf, se = sw.get("sigma_flex_1"), sw.get("sigma_ext_1")
    out.update({
        "i_flex_1": float(jf) if pd.notna(jf) else np.nan,
        "i_ext_1": float(je) if pd.notna(je) else np.nan,
        "sigma_flex_1": float(sf) if pd.notna(sf) else np.nan,
        "sigma_ext_1": float(se) if pd.notna(se) else np.nan,
        "protocol": str(sw.get("intervention", "")),
    })
    shams = proto[proto.intervention.astype(str) == "sham"]
    matches = []
    for _, r in shams.iterrows():
        if (_close(r.get("i_flex_1", r.get("i_flex_0")), jf)
                and _close(r.get("i_ext_1", r.get("i_ext_0")), je)
                and _close(r.get("sigma_flex_1", r.get("sigma_flex_0")), sf)
                and _close(r.get("sigma_ext_1", r.get("sigma_ext_0")), se)):
            matches.append(str(r.pair))
    if not matches:
        out["reason"] = "no sham with same endpoint currents and both sigma components"
        return out
    if len(set(matches)) > 1:
        # Prefer the sham whose currents/sigma are an exact name match; still require unique key.
        uniq = sorted(set(matches))
        out["reason"] = f"multiple shams: {uniq}"
        out["sham_pair"] = uniq[0] if len(uniq) == 1 else None
        if len(uniq) > 1:
            # Prefer dedicated fixsig sham when switch is current_only_fixed_sigma
            if str(sw.get("intervention")) == "current_only_fixed_sigma":
                pref = [m for m in uniq if m.startswith("fixsig_sham")]
            else:
                pref = [m for m in uniq if m.startswith("sham_") and not m.startswith("fixsig")]
            if len(pref) == 1:
                out["sham_pair"] = pref[0]
                out["available"] = True
                out["reason"] = "matched endpoint J and both sigma"
                return out
            return out
    out["sham_pair"] = matches[0]
    out["available"] = True
    out["reason"] = "matched endpoint J and both sigma"
    return out


def sham_lookup(proto: pd.DataFrame) -> dict[str, dict]:
    return {p: match_sham_row(proto, p) for p in proto.pair.astype(str).tolist()}


def select_plot_rows(bands: pd.DataFrame, proto: pd.DataFrame, stat: pd.DataFrame,
                     panel_id: str, metric: str, cycle_max: int = 11) -> tuple[pd.DataFrame, dict]:
    info = match_sham_row(proto, panel_id)
    rows = []
    sw = bands[(bands.transition.astype(str) == panel_id)
               & (bands.control_type.astype(str) == "switch")
               & (bands.metric.astype(str) == metric)
               & (bands.cycle_index.between(0, cycle_max))].copy()
    sw = sw.sort_values("cycle_index")
    proto_row = proto[proto.pair.astype(str) == panel_id]
    jf = float(proto_row.i_flex_1.iloc[0]) if len(proto_row) else np.nan
    je = float(proto_row.i_ext_1.iloc[0]) if len(proto_row) else np.nan
    sf = float(proto_row.sigma_flex_1.iloc[0]) if len(proto_row) else np.nan
    se = float(proto_row.sigma_ext_1.iloc[0]) if len(proto_row) else np.nan
    for _, r in sw.iterrows():
        rows.append({
            "panel_id": panel_id, "series_role": "switch", "source_transition": panel_id,
            "i_flex_1": jf, "i_ext_1": je, "sigma_flex_1": sf, "sigma_ext_1": se,
            "metric": metric, "cycle_index": int(r.cycle_index), "n_runs": int(r.n_runs),
            "median": float(r["median"]), "ci_lo": float(r["lo"]), "ci_hi": float(r["hi"]),
            "source_file": "06_statistics/switch_cycle_bands.csv",
        })
    sham_ok = bool(info["available"]) and info["sham_pair"] not in (None, F05_FORBIDDEN_SHAM)
    if sham_ok:
        gs = bands[(bands.transition.astype(str) == info["sham_pair"])
                   & (bands.control_type.astype(str) == "sham_end")
                   & (bands.metric.astype(str) == metric)
                   & (bands.cycle_index.between(0, cycle_max))].copy()
        for _, r in gs.iterrows():
            rows.append({
                "panel_id": panel_id, "series_role": "sham_end",
                "source_transition": info["sham_pair"],
                "i_flex_1": info["i_flex_1"], "i_ext_1": info["i_ext_1"],
                "sigma_flex_1": info["sigma_flex_1"], "sigma_ext_1": info["sigma_ext_1"],
                "metric": metric, "cycle_index": int(r.cycle_index), "n_runs": int(r.n_runs),
                "median": float(r["median"]), "ci_lo": float(r["lo"]), "ci_hi": float(r["hi"]),
                "source_file": "06_statistics/switch_cycle_bands.csv",
            })
    stat_ok = False
    stat_val = np.nan
    if len(stat) and metric == "C":
        hit = stat[stat.pair.astype(str) == panel_id]
        if len(hit) and int(hit.iloc[0].get("stationary_available", 0)) == 1:
            stat_ok = True
            stat_val = float(hit.iloc[0]["stat_C_median"])
            for ci in range(0, cycle_max + 1):
                rows.append({
                    "panel_id": panel_id, "series_role": "stationary",
                    "source_transition": panel_id,
                    "i_flex_1": jf, "i_ext_1": je, "sigma_flex_1": sf, "sigma_ext_1": se,
                    "metric": metric, "cycle_index": ci, "n_runs": np.nan,
                    "median": stat_val, "ci_lo": np.nan, "ci_hi": np.nan,
                    "source_file": "06_statistics/stationary_endpoints.csv",
                })
    meta = {
        "panel_id": panel_id, "metric": metric, "cycle_index_min": 0, "cycle_index_max": cycle_max,
        "switch": panel_id,
        "sham": info["sham_pair"] if sham_ok else None,
        "sham_available": sham_ok,
        "sham_reason": info["reason"] if info["available"] else (info["reason"] or "контроль недоступен"),
        "endpoint_J": [info["i_flex_1"], info["i_ext_1"]],
        "endpoint_sigma": [info["sigma_flex_1"], info["sigma_ext_1"]],
        "protocol": info["protocol"],
        "stationary": stat_ok,
        "keys": {
            "switch": {"transition": panel_id, "control_type": "switch", "metric": metric},
            "sham_end": {"transition": info["sham_pair"], "control_type": "sham_end", "metric": metric} if sham_ok else None,
            "stationary": {"pair": panel_id, "metric": "C"} if stat_ok else None,
        },
    }
    return pd.DataFrame(rows), meta


def regression_c0(plot: pd.DataFrame) -> list[dict]:
    rows = []
    for panel, exp in F05_SHAM_C0_REGRESSION.items():
        g = plot[(plot.panel_id == panel) & (plot.series_role == "sham_end")
                 & (plot.metric == "C") & (plot.cycle_index == 0)]
        if g.empty:
            rows.append({"panel_id": panel, "expected": exp, "actual": None, "ok": False,
                         "reason": "no sham_end cycle 0 in plot data"})
            continue
        actual = float(g["median"].iloc[0])
        src = str(g["source_transition"].iloc[0])
        forbid = src == F05_FORBIDDEN_SHAM or abs(actual - F05_FORBIDDEN_C0) < 5e-5
        ok = (abs(actual - exp) < 5e-5) and not forbid
        rows.append({"panel_id": panel, "expected": exp, "actual": actual,
                     "source_transition": src, "ok": ok, "forbidden_sham": forbid})
    return rows
