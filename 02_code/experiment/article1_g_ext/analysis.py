"""Aggregation, interval extraction, frozen refine/confirm selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import P_NOMINAL, wilson_ci


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (i_f, i_e), g in df.groupby(["i_flex", "i_ext"]):
        g_ok = g[g["numeric_ok"].fillna(1).astype(int) == 1]
        n = int(len(g))
        n_num = int((g["numeric_ok"].fillna(1).astype(int) == 0).sum())
        n_ok = int(len(g_ok))
        k = int(g_ok["muscle_working"].sum()) if n_ok else 0
        k_act = int(g_ok["active_both"].sum()) if n_ok else 0
        k_val = int(g_ok["phase_valid"].sum()) if n_ok and "phase_valid" in g_ok else int(g_ok["plv"].notna().sum()) if n_ok else 0
        lo, hi = wilson_ci(k, n_ok) if n_ok else (np.nan, np.nan)
        loa, hia = wilson_ci(k_act, n_ok) if n_ok else (np.nan, np.nan)
        lov, hiv = wilson_ci(k_val, n_ok) if n_ok else (np.nan, np.nan)
        val = g_ok[g_ok["plv"].notna()] if n_ok else g_ok
        act = g_ok[g_ok["active_both"] == 1] if n_ok else g_ok
        j = float(g["J"].iloc[0]) if "J" in g.columns else round(0.5 * (i_f + i_e), 6)
        di = float(g["dI"].iloc[0]) if "dI" in g.columns else round(i_f - i_e, 6)
        src = ",".join(sorted(g["source"].astype(str).unique())) if "source" in g.columns else ""
        n_src = int(g["source"].nunique()) if "source" in g.columns else 1
        rows.append({
            "i_flex": i_f, "i_ext": i_e, "J": j, "dI": di, "source": src, "mixed_precision": int(n_src > 1),
            "n_runs": n, "n_numeric_fail": n_num, "n_ok": n_ok, "n_confirm": int((g["source"] == "confirm60").sum()) if "source" in g.columns else 0,
            "k_working": k, "p_working": (k / n_ok) if n_ok else np.nan, "p_w_ci_low": lo, "p_w_ci_high": hi,
            "nominal": int(n_ok >= 12 and k / n_ok >= P_NOMINAL) if n_ok else 0,
            "strict": int(n_ok >= 12 and lo >= P_NOMINAL) if n_ok and np.isfinite(lo) else 0,
            "k_active_both": k_act, "p_active": (k_act / n_ok) if n_ok else np.nan, "p_act_ci_low": loa, "p_act_ci_high": hia,
            "k_valid_phase": k_val, "p_valid": (k_val / n_ok) if n_ok else np.nan, "p_val_ci_low": lov, "p_val_ci_high": hiv,
            "p_invalid_phase": (1.0 - k_val / n_ok) if n_ok else np.nan,
            "plv_median_valid": float(val["plv"].median()) if len(val) else np.nan,
            "phase_deg_circmean_valid": float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(val["phase_deg"].to_numpy(float))))))) if len(val) else np.nan,
            "phase_error_median_valid": float(val["phase_error_deg"].median()) if len(val) else np.nan,
            "freq_median_active": float(act["freq_hz"].median()) if len(act) else np.nan,
            "amp_median_active": float(0.5 * (act["amp_flex"] + act["amp_ext"]).median()) if len(act) else np.nan,
            "cv_median_active": float(act["cv"].median()) if len(act) else np.nan,
            "coact_median_active": float(act["coactivation"].median()) if len(act) else np.nan,
            "share_1to1_median_active": float(act["share_1to1"].median()) if len(act) and "share_1to1" in act else np.nan,
            "n_freq_outside": int(g_ok["freq_outside_band"].sum()) if n_ok and "freq_outside_band" in g_ok else 0,
            "k_stable_alt": int((g_ok["pattern_class"] == "stable_alternation").sum()) if n_ok and "pattern_class" in g_ok else k,
            "k_wrong_phase": int((g_ok["pattern_class"] == "high_plv_wrong_phase").sum()) if n_ok and "pattern_class" in g_ok else 0,
            "k_irregular": int((g_ok["pattern_class"] == "irregular").sum()) if n_ok and "pattern_class" in g_ok else 0,
            "k_no_activity": int((g_ok["pattern_class"] == "no_activity").sum()) if n_ok and "pattern_class" in g_ok else 0,
            "confirmed": int(("confirm60" in src) and n_ok >= 60) if src else 0,
        })
    return pd.DataFrame(rows).sort_values(["J", "dI", "i_flex", "i_ext"])


def di_intervals(agg: pd.DataFrame, j: float, col: str = "nominal") -> list[dict]:
    g = agg[np.isclose(agg["J"], j)].drop_duplicates(["dI"]).sort_values("dI")
    if g.empty:
        return []
    out, start = [], None
    prev = None
    for r in g.itertuples():
        on = int(getattr(r, col)) == 1
        if on and start is None:
            start = float(r.dI)
        if start is not None and (not on):
            out.append({"J": j, "criterion": col, "dI_lo": start, "dI_hi": float(prev), "open_left": False, "open_right": False})
            start = None
        prev = float(r.dI)
    if start is not None:
        dmin, dmax = float(g["dI"].min()), float(g["dI"].max())
        out.append({
            "J": j, "criterion": col, "dI_lo": start, "dI_hi": dmax,
            "open_left": bool(np.isclose(start, dmin)),
            "open_right": bool(np.isclose(dmax, float(g["dI"].max()))),
        })
    for row in out:
        row["width"] = float(row["dI_hi"] - row["dI_lo"])
        row["center"] = 0.5 * (row["dI_lo"] + row["dI_hi"])
        row["symmetric"] = bool(abs(row["center"]) <= 0.25 and abs(abs(row["dI_lo"]) - abs(row["dI_hi"])) <= 0.5)
    return out


def refine_di_values(coarse: pd.DataFrame) -> list[tuple[float, float]]:
    extra = set()
    for j, g in coarse.groupby("J"):
        g = g.drop_duplicates("dI").sort_values("dI")
        if len(g) < 2:
            continue
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            hit = False
            for thr in (0.20, 0.80):
                pa, pb = a["p_working"], b["p_working"]
                if np.isfinite(pa) and np.isfinite(pb) and ((pa <= thr <= pb) or (pb <= thr <= pa)):
                    hit = True
            if a.get("k_valid_phase", 0) >= 5 and b.get("k_valid_phase", 0) >= 5:
                ea, eb = a["phase_error_median_valid"], b["phase_error_median_valid"]
                if np.isfinite(ea) and np.isfinite(eb) and ((ea - 30) * (eb - 30) <= 0):
                    hit = True
                pla, plb = a["plv_median_valid"], b["plv_median_valid"]
                if np.isfinite(pla) and np.isfinite(plb) and abs(pla - plb) >= 0.15:
                    hit = True
            if hit:
                d0, d1 = float(a["dI"]), float(b["dI"])
                lo, hi = min(d0, d1), max(d0, d1)
                for x in np.round(np.arange(lo + 0.5, hi - 1e-9, 0.5), 2):
                    extra.add((round(float(j), 6), float(x)))
    return sorted(extra)


def confirm_points(survey_agg: pd.DataFrame) -> list[tuple[float, float]]:
    pts = set()
    from experiment.article1_g_ext.common import J_LIST, currents_from_jd

    for j in J_LIST:
        pair = currents_from_jd(j, 0.0)
        if pair:
            pts.add(pair)
        g = survey_agg[np.isclose(survey_agg["J"], j)].drop_duplicates("dI").sort_values("dI")
        if g.empty:
            continue
        work = g["p_working"].to_numpy(float)
        di = g["dI"].to_numpy(float)
        ge = work >= 0.50
        if ge.any():
            i0 = int(np.flatnonzero(ge)[0])
            i1 = int(np.flatnonzero(ge)[-1])
            pts.add((float(g.iloc[i0]["i_flex"]), float(g.iloc[i0]["i_ext"])))
            pts.add((float(g.iloc[i1]["i_flex"]), float(g.iloc[i1]["i_ext"])))
        for i in range(len(g) - 1):
            a, b = g.iloc[i], g.iloc[i + 1]
            for thr in (0.20, 0.80):
                if np.isfinite(a["p_working"]) and np.isfinite(b["p_working"]):
                    if (a["p_working"] <= thr <= b["p_working"]) or (b["p_working"] <= thr <= a["p_working"]):
                        pts.add((float(a["i_flex"]), float(a["i_ext"])))
                        pts.add((float(b["i_flex"]), float(b["i_ext"])))
    mid = survey_agg[(survey_agg["p_working"] > 0.05) & (survey_agg["p_working"] < 0.95)]
    for r in mid.itertuples():
        pts.add((float(r.i_flex), float(r.i_ext)))
    hi = survey_agg[(survey_agg["i_flex"] >= 32) | (survey_agg["i_ext"] >= 32)]
    hi = hi[hi["p_working"] >= 0.50]
    for r in hi.itertuples():
        pts.add((float(r.i_flex), float(r.i_ext)))
    pts.add((40.0, 40.0))
    nom = survey_agg[(survey_agg["p_working"] >= 0.80) & (np.isclose(survey_agg["dI"], 0.0))]
    if len(nom):
        r = nom.sort_values("J").iloc[-1]
        pts.add((float(r.i_flex), float(r.i_ext)))
    ext = survey_agg[(np.isclose(survey_agg["J"], 6.0)) & (survey_agg["p_working"] <= 0.05)]
    if len(ext):
        r = ext.assign(absd=ext["dI"].abs()).sort_values("absd").iloc[-1]
        pts.add((float(r.i_flex), float(r.i_ext)))
    out = []
    for i_f, i_e in pts:
        if i_f >= 0 and i_e >= 0:
            out.append((round(i_f, 6), round(i_e, 6)))
    return sorted(set(out))
