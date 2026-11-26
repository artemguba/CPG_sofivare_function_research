"""Per-run tables, Wilson, McNemar (Holm), overlap identity, representative seeds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import binomtest

from experiment.article1_g_close.common import (
    MAIN_PAIRS,
    N_CONFIRM,
    N_JOBS_MAP,
    P_NOMINAL,
    SCORE_MS,
    append_log,
    holm,
    md_table,
    wilson_ci,
    write_json,
)
from experiment.article1_g_close.s00_setup import current_run
from experiment.article1_g_close.scoring import extra_from_rec

WAVE_PTS = ((120.0, 120.0), (50.0, 190.0), (190.0, 50.0), (200.0, 200.0))
ORDER_COLS = (
    "n_peak_pairs", "n_flex_first", "n_ext_first", "p_flex_first", "peak_order",
    "cv_flex", "cv_ext", "delay_flex_to_ext_ms", "delay_ext_to_flex_ms",
)


def _order_from_trace(trace: str) -> dict:
    empty = {k: (np.nan if k != "peak_order" else "undefined") for k in ORDER_COLS}
    if not isinstance(trace, str) or not trace:
        return empty
    path = Path(trace)
    if not path.exists():
        return empty
    z = np.load(path)
    rec = {"t_ms": z["t_ms"], "F_flex": z["F_flex"], "F_ext": z["F_ext"]}
    ex = extra_from_rec(rec, score_ms=SCORE_MS)
    return {k: ex.get(k, empty[k]) for k in ORDER_COLS}


def attach_peak_order(run: Path, df: pd.DataFrame) -> pd.DataFrame:
    if "delay_flex_to_ext_ms" in df.columns and df["delay_flex_to_ext_ms"].notna().any():
        return df
    traces = df["trace"].fillna("").astype(str).tolist() if "trace" in df.columns else [""] * len(df)
    rows = Parallel(n_jobs=N_JOBS_MAP, prefer="processes")(delayed(_order_from_trace)(tr) for tr in traces)
    extra = pd.DataFrame(rows)
    for c in extra.columns:
        df[c] = extra[c].to_numpy()
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (i_f, i_e), g in df.groupby(["i_flex", "i_ext"]):
        n = int(len(g))
        n_ok = int((g["numeric_ok"].fillna(1) == 1).sum())
        gok = g[g["numeric_ok"].fillna(1) == 1]
        k = int(gok["muscle_working"].sum()) if n_ok else 0
        lo, hi = wilson_ci(k, n_ok) if n_ok else (np.nan, np.nan)
        val = gok[gok["plv"].notna()] if n_ok else gok
        k_val = int(len(val))
        ident_err = float(gok["C_identity_abs_err"].max()) if n_ok and "C_identity_abs_err" in gok else np.nan
        j = float(g["J"].iloc[0]) if "J" in g.columns else 0.5 * (i_f + i_e)
        d = float(g["D"].iloc[0]) if "D" in g.columns else 0.5 * (i_f - i_e)
        fam = str(g["stage"].iloc[0])
        rows.append({
            "i_flex": i_f, "i_ext": i_e, "J": j, "D": d, "n_runs": n, "n_ok": n_ok,
            "k_working": k, "p_working": k / n_ok if n_ok else np.nan, "p_w_ci_low": lo, "p_w_ci_high": hi,
            "nominal": int(n_ok >= 12 and k / n_ok >= P_NOMINAL) if n_ok else 0,
            "strict": int(n_ok >= 12 and lo >= P_NOMINAL) if n_ok and np.isfinite(lo) else 0,
            "k_valid_phase": k_val, "p_valid_phase": k_val / n_ok if n_ok else np.nan,
            "plv_median_valid": float(val["plv"].median()) if k_val else np.nan,
            "n_plv_median": k_val,
            "phase_error_median_valid": float(val["phase_error_deg"].median()) if k_val else np.nan,
            "C_median": float(gok["C"].median()) if n_ok and "C" in gok else np.nan,
            "A_over_S_median": float(gok["A_over_S"].median()) if n_ok and "A_over_S" in gok else np.nan,
            "pulse_width_mean_ms_median": float(gok["pulse_width_mean_ms"].median()) if n_ok and "pulse_width_mean_ms" in gok else np.nan,
            "amp_flex_median": float(gok["amp_flex"].median()) if n_ok and "amp_flex" in gok else np.nan,
            "amp_ext_median": float(gok["amp_ext"].median()) if n_ok and "amp_ext" in gok else np.nan,
            "freq_flex_median": float(gok["freq_flex_hz"].median()) if n_ok and "freq_flex_hz" in gok else np.nan,
            "freq_ext_median": float(gok["freq_ext_hz"].median()) if n_ok and "freq_ext_hz" in gok else np.nan,
            "cv_flex_median": float(gok["cv_flex"].median()) if n_ok and "cv_flex" in gok else np.nan,
            "cv_ext_median": float(gok["cv_ext"].median()) if n_ok and "cv_ext" in gok else np.nan,
            "duty_flex_median": float(gok["duty_flex_pulse"].median()) if n_ok and "duty_flex_pulse" in gok else np.nan,
            "duty_ext_median": float(gok["duty_ext_pulse"].median()) if n_ok and "duty_ext_pulse" in gok else np.nan,
            "trough_flex_median": float(gok["trough_flex"].median()) if n_ok and "trough_flex" in gok else np.nan,
            "trough_ext_median": float(gok["trough_ext"].median()) if n_ok and "trough_ext" in gok else np.nan,
            "coact_dur_median": float(gok["coact_duration_frac"].median()) if n_ok and "coact_duration_frac" in gok else np.nan,
            "p_flex_first_median": float(gok["p_flex_first"].median()) if n_ok and "p_flex_first" in gok else np.nan,
            "delay_fe_median": float(gok["delay_flex_to_ext_ms"].median()) if n_ok and "delay_flex_to_ext_ms" in gok else np.nan,
            "delay_ef_median": float(gok["delay_ext_to_flex_ms"].median()) if n_ok and "delay_ext_to_flex_ms" in gok else np.nan,
            "k_flex_leads": int((gok["peak_order"] == "flex_leads").sum()) if n_ok and "peak_order" in gok else 0,
            "k_ext_leads": int((gok["peak_order"] == "ext_leads").sum()) if n_ok and "peak_order" in gok else 0,
            "k_alternating": int((gok["peak_order"] == "alternating").sum()) if n_ok and "peak_order" in gok else 0,
            "coact_median": float(gok["coactivation"].median()) if n_ok else np.nan,
            "freq_median": float(gok["freq_hz"].median()) if n_ok else np.nan,
            "identity_max_abs_err": ident_err,
            "identity_ok_all": int(n_ok and ident_err < 1e-8) if np.isfinite(ident_err) else 0,
            "k_fail_coact": int((gok["fail_reasons"].astype(str).str.contains("coactivation")).sum()) if n_ok else 0,
            "k_fail_plv": int((gok["fail_reasons"].astype(str).str.contains("plv")).sum()) if n_ok else 0,
            "k_fail_phase": int((gok["fail_reasons"].astype(str).str.contains("phase")).sum()) if n_ok else 0,
        })
    return pd.DataFrame(rows).sort_values(["J", "D", "i_flex"])


def mcnemar_pair(df: pd.DataFrame, a, b) -> dict:
    ga = df[(np.isclose(df["i_flex"], a[0])) & (np.isclose(df["i_ext"], a[1]))].set_index("noise_seed")
    gb = df[(np.isclose(df["i_flex"], b[0])) & (np.isclose(df["i_ext"], b[1]))].set_index("noise_seed")
    idx = ga.index.intersection(gb.index)
    xa = ga.loc[idx, "muscle_working"].to_numpy(int)
    xb = gb.loc[idx, "muscle_working"].to_numpy(int)
    n10 = int(((xa == 1) & (xb == 0)).sum())  # a works, b fails
    n01 = int(((xa == 0) & (xb == 1)).sum())
    n11 = int(((xa == 1) & (xb == 1)).sum())
    n00 = int(((xa == 0) & (xb == 0)).sum())
    n_disc = n10 + n01
    if n_disc == 0:
        p = 1.0
    else:
        p = float(binomtest(n10, n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "a": f"({a[0]:g},{a[1]:g})", "b": f"({b[0]:g},{b[1]:g})",
        "n": int(len(idx)), "n11": n11, "n10": n10, "n01": n01, "n00": n00,
        "p_a": float(xa.mean()), "p_b": float(xb.mean()), "p_mcnemar": p,
    }


def waveform_compare(df: pd.DataFrame) -> pd.DataFrame:
    pts = ((120.0, 120.0), (50.0, 190.0), (190.0, 50.0), (200.0, 200.0))
    rows = []
    for a, b in pts:
        g = df[(np.isclose(df["i_flex"], a)) & (np.isclose(df["i_ext"], b))]
        def med(col):
            return float(g[col].median()) if col in g and len(g) else float("nan")
        n = int(len(g))
        n_fl = int((g["peak_order"] == "flex_leads").sum()) if "peak_order" in g else 0
        n_el = int((g["peak_order"] == "ext_leads").sum()) if "peak_order" in g else 0
        n_alt = int((g["peak_order"] == "alternating").sum()) if "peak_order" in g else 0
        freq = med("freq_hz")
        rows.append({
            "i_flex": a, "i_ext": b, "n": n,
            "amp_flex": med("amp_flex"), "amp_ext": med("amp_ext"),
            "freq_flex_hz": med("freq_flex_hz"), "freq_ext_hz": med("freq_ext_hz"), "freq_hz": freq,
            "half_period_ms": 500.0 / freq if np.isfinite(freq) and freq > 0 else float("nan"),
            "cv_flex": med("cv_flex"), "cv_ext": med("cv_ext"), "cv": med("cv"),
            "pulse_width_flex_ms": med("pulse_width_flex_ms"), "pulse_width_ext_ms": med("pulse_width_ext_ms"),
            "duty_flex": med("duty_flex_pulse"), "duty_ext": med("duty_ext_pulse"),
            "trough_flex": med("trough_flex"), "trough_ext": med("trough_ext"),
            "coact_duration_frac": med("coact_duration_frac"), "C": med("C"),
            "delay_flex_to_ext_ms": med("delay_flex_to_ext_ms"),
            "delay_ext_to_flex_ms": med("delay_ext_to_flex_ms"),
            "p_flex_first": med("p_flex_first"),
            "k_flex_leads": n_fl, "k_ext_leads": n_el, "k_alternating": n_alt,
            "majority_order": "flex_leads" if n_fl > n_el and n_fl > n_alt else (
                "ext_leads" if n_el > n_fl and n_el > n_alt else ("alternating" if n_alt >= n_fl and n_alt >= n_el else "mixed")
            ),
        })
    return pd.DataFrame(rows)


def pick_rep(g: pd.DataFrame) -> int:
    if g.empty:
        return 90000
    x = g["coactivation"].to_numpy(float)
    if not np.isfinite(x).any():
        return int(g["noise_seed"].min())
    med = np.nanmedian(x)
    g2 = g.assign(dev=(g["coactivation"] - med).abs()).sort_values(["dev", "noise_seed"])
    return int(g2["noise_seed"].iloc[0])


def main() -> None:
    run = current_run()
    df = pd.read_csv(run / "raw" / "confirm_runs.csv", low_memory=False)
    df = attach_peak_order(run, df)
    df.to_csv(run / "raw" / "confirm_runs.csv", index=False)
    df.to_csv(run / "05_processed" / "confirm_runs.csv", index=False)
    agg = aggregate(df)
    agg.to_csv(run / "05_processed" / "confirm_points.csv", index=False)
    pairs = []
    for a, b, name in MAIN_PAIRS:
        row = mcnemar_pair(df, a, b)
        row["comparison"] = name
        pairs.append(row)
    pdf = pd.DataFrame(pairs)
    if len(pdf):
        adj = holm(pdf["p_mcnemar"].to_numpy(float))
        pdf["p_holm"] = adj
        pdf["sig_holm_0.05"] = (pdf["p_holm"] < 0.05).astype(int)
    pdf.to_csv(run / "06_statistics" / "mcnemar_main.csv", index=False)
    reps = []
    for pt in ((20.0, 20.0), (120.0, 120.0), (50.0, 190.0), (190.0, 50.0), (200.0, 200.0)):
        g = df[(np.isclose(df["i_flex"], pt[0])) & (np.isclose(df["i_ext"], pt[1]))]
        reps.append({"i_flex": pt[0], "i_ext": pt[1], "noise_seed": pick_rep(g)})
    write_json(run / "06_statistics" / "representative_seeds.json", {"rule": "median coactivation, tie=lower seed", "points": reps})
    err = float(df["C_identity_abs_err"].max()) if "C_identity_abs_err" in df else np.nan
    n_id = int((df["C_identity_abs_err"] < 1e-8).sum()) if "C_identity_abs_err" in df else 0
    write_json(run / "06_statistics" / "identity_check.json", {
        "n_runs": int(len(df)), "n_identity_ok": n_id, "max_abs_err": err,
        "pass": bool(np.isfinite(err) and err < 1e-8),
    })
    j120 = agg[np.isclose(agg["J"], 120)].sort_values("D")
    (run / "06_statistics" / "J120_slice.md").write_text(
        "# Срез J=120\n\n" + md_table(j120[["D", "i_flex", "i_ext", "k_working", "n_ok", "p_working", "p_w_ci_low", "p_w_ci_high", "nominal", "plv_median_valid", "n_plv_median", "phase_error_median_valid", "C_median", "pulse_width_mean_ms_median"]], ".3g") + "\n",
        encoding="utf-8",
    )
    (run / "06_statistics" / "mcnemar.md").write_text("# Мак-Немар\n\n" + md_table(pdf, ".3g") + "\n", encoding="utf-8")
    key_pts = ((20.0, 20.0), (120.0, 120.0), (50.0, 190.0), (190.0, 50.0), (200.0, 200.0))
    hp_rows = []
    for a, b in key_pts:
        g = df[(np.isclose(df["i_flex"], a)) & (np.isclose(df["i_ext"], b))]
        n = int(len(g))
        n_dis = int(g["hilbert_peak_angle_disagree"].fillna(0).sum()) if "hilbert_peak_angle_disagree" in g else 0
        both = g[g["phase_error_deg"].notna() & g["phase_error_peaks_deg"].notna()] if "phase_error_peaks_deg" in g else g.iloc[0:0]
        med_h = float(both["phase_error_deg"].median()) if len(both) else float("nan")
        med_p = float(both["phase_error_peaks_deg"].median()) if len(both) else float("nan")
        hp_rows.append({
            "i_flex": a, "i_ext": b, "n": n, "n_phase_both": int(len(both)),
            "n_hilbert_peak_disagree": n_dis, "phase_error_hilbert_median": med_h,
            "phase_error_peaks_median": med_p,
        })
    hpdf = pd.DataFrame(hp_rows)
    hpdf.to_csv(run / "06_statistics" / "hilbert_vs_peaks.csv", index=False)
    (run / "06_statistics" / "hilbert_vs_peaks.md").write_text(
        "# Гильберт vs пики (confirm, ключевые точки)\n\n" + md_table(hpdf, ".3g") + "\n",
        encoding="utf-8",
    )
    thr_rows = []
    for a, b in ((120.0, 120.0), (50.0, 190.0), (190.0, 50.0), (200.0, 200.0)):
        g = df[(np.isclose(df["i_flex"], a)) & (np.isclose(df["i_ext"], b))]
        w20 = 0.5 * (g["pulse_width_flex_ms_thr20"] + g["pulse_width_ext_ms_thr20"]) if "pulse_width_flex_ms_thr20" in g else g["pulse_width_mean_ms"]
        w30 = 0.5 * (g["pulse_width_flex_ms_thr30"] + g["pulse_width_ext_ms_thr30"]) if "pulse_width_flex_ms_thr30" in g else g["pulse_width_mean_ms"]
        thr_rows.append({
            "i_flex": a, "i_ext": b, "n": int(len(g)),
            "width_thr20": float(np.nanmedian(w20)) if len(g) else float("nan"),
            "width_thr25": float(g["pulse_width_mean_ms"].median()) if len(g) else float("nan"),
            "width_thr30": float(np.nanmedian(w30)) if len(g) else float("nan"),
            "C_median": float(g["C"].median()) if "C" in g else float("nan"),
        })
    tdf = pd.DataFrame(thr_rows)
    tdf.to_csv(run / "06_statistics" / "pulse_threshold_sensitivity.csv", index=False)
    (run / "06_statistics" / "pulse_threshold_sensitivity.md").write_text(
        "# Чувствительность порога импульса 0.20 / 0.25 / 0.30\n\n" + md_table(tdf, ".3g") + "\n",
        encoding="utf-8",
    )
    wf = waveform_compare(df)
    wf.to_csv(run / "06_statistics" / "waveform_compare.csv", index=False)
    (run / "06_statistics" / "waveform_compare.md").write_text(
        "# Форма сигналов: (120,120), (50,190), (190,50), (200,200)\n\n"
        "Медианы по 60 запускам. Порядок: медианные задержки flex→следующий ext и ext→следующий flex; "
        "flex_leads если задержка flex→ext короче более чем на 10% (и наоборот); иначе alternating.\n\n"
        + md_table(wf, ".3g") + "\n",
        encoding="utf-8",
    )
    append_log(run, f"s04: points={len(agg)} identity_max_err={err} mcnemar={len(pdf)}")


if __name__ == "__main__":
    main()
