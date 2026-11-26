"""Switch analysis without settle times. Early 0-400 ms and per-cycle vs sham/stationary."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_g_final.common import append_log, write_json
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.stats import bootstrap_median_ci, mean_diff_ci
from experiment.article1_muscle.common import wilson_ci


def _reclass_prefix(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    cols = {}
    for k in ("amp_flex", "amp_ext", "n_cycles", "cv", "C", "phase_error_peaks_deg", "freq_hz",
              "freq_flex_hz", "freq_ext_hz", "share_1to1"):
        src = f"{prefix}{k}"
        if src in df.columns:
            cols[k] = df[src]
    if not cols:
        return df
    out = reclassify_frame(pd.DataFrame(cols))
    df = df.copy()
    df[f"{prefix}atlas_type"] = out["atlas_type"].to_numpy()
    df[f"{prefix}atlas_reason"] = out["atlas_reason"].to_numpy()
    return df


def _ci_table(g: pd.DataFrame, cols: list[str], tag: str) -> dict:
    rec = {"tag": tag, "n": int(len(g))}
    for col in cols:
        if col not in g.columns:
            continue
        med, lo, hi = bootstrap_median_ci(g[col].to_numpy())
        rec[f"{col}_median"] = med
        rec[f"{col}_lo"] = lo
        rec[f"{col}_hi"] = hi
    return rec


def _cycle_band(cyc: pd.DataFrame, pair: str, sham: int, metric: str, max_c: int = 12) -> pd.DataFrame:
    g = cyc[(cyc["pair"] == pair) & (cyc["sham"] == sham)]
    rows = []
    for ci, sub in g.groupby("cycle_index"):
        if int(ci) >= max_c:
            continue
        # one value per independent run: if multiple rows per seed at same cycle, take first
        if "noise_seed" in sub.columns:
            sub = sub.groupby("noise_seed", as_index=False).first()
        med, lo, hi = bootstrap_median_ci(sub[metric].to_numpy(), n_boot=400, seed=int(ci) + 11)
        rows.append({"pair": pair, "sham": sham, "cycle_index": int(ci), "metric": metric,
                     "median": med, "lo": lo, "hi": hi, "n_runs": int(len(sub))})
    return pd.DataFrame(rows)


def main() -> None:
    run = current_run()
    sw = pd.read_csv(run / "05_processed" / "switch_runs.csv", low_memory=False)
    sw = _reclass_prefix(sw, "pre_")
    sw = _reclass_prefix(sw, "post_")
    sw.to_csv(run / "05_processed" / "switch_runs.csv", index=False)

    cyc_p = run / "05_processed" / "switch_cycles.csv"
    cyc = pd.read_csv(cyc_p, low_memory=False) if cyc_p.exists() else pd.DataFrame()

    map_p = run / "05_processed" / "map_points.csv"
    mpts = pd.read_csv(map_p) if map_p.exists() else pd.DataFrame()

    early_cols = [c for c in ("early_C", "early_amp_flex", "early_amp_ext", "early_mean_flex",
                              "early_mean_ext", "early_dF_flex", "early_dF_ext") if c in sw.columns]
    rel = sw[(sw["noise_mode"] == "relative") | (~sw["pair"].astype(str).str.startswith("fact_"))]
    rel = sw[~sw["pair"].astype(str).str.startswith("fact_")].copy()

    early_rows, summ = [], []
    bands = []
    main_pairs = [p for p in rel["pair"].unique() if not str(p).startswith("sham_") and not str(p).endswith(tuple(f"_ph{i}" for i in range(4)))]
    # keep *_fwd *_rev and onset
    main_pairs = [p for p in rel["pair"].unique()
                  if (str(p).endswith("_fwd") or str(p).endswith("_rev") or str(p).startswith("onset"))
                  and "_ph" not in str(p)]

    for pair in main_pairs:
        g = rel[(rel["pair"] == pair) & (rel["sham"] == 0)]
        if g.empty:
            continue
        a0, b0 = float(g["i_flex_0"].iloc[0]), float(g["i_ext_0"].iloc[0])
        a1, b1 = float(g["i_flex_1"].iloc[0]), float(g["i_ext_1"].iloc[0])
        sham_start = rel[(rel["sham"] == 1) & np.isclose(rel["i_flex_0"], a0) & np.isclose(rel["i_ext_0"], b0)]
        sham_end = rel[(rel["sham"] == 1) & np.isclose(rel["i_flex_0"], a1) & np.isclose(rel["i_ext_0"], b1)]
        early_rows.append(_ci_table(g, early_cols, f"{pair}|switch"))
        if len(sham_start):
            early_rows.append(_ci_table(sham_start, early_cols, f"{pair}|sham_start"))
        if len(sham_end):
            early_rows.append(_ci_table(sham_end, early_cols, f"{pair}|sham_end"))
        # switch vs sham_end on early_C
        if len(g) and len(sham_end) and "early_C" in g.columns:
            d, lo, hi = mean_diff_ci(g["early_C"], sham_end["early_C"])
        else:
            d, lo, hi = np.nan, np.nan, np.nan
        onset = bool(np.isclose(a0, 0.0) and np.isclose(b0, 0.0) and np.isclose(a1, 20.0) and np.isclose(b1, 20.0))
        note = "rhythm onset from rest (both inactive) to (20,20)" if onset else ""
        if np.isclose(a0, 4.0) or np.isclose(a1, 4.0):
            note = "do not call (4,4) rest onset"
        k_post_uni = int((g["post_atlas_type"] == "unilateral").sum()) if "post_atlas_type" in g else 0
        k_pre_rest = int((g["pre_atlas_type"] == "inactive").sum()) if "pre_atlas_type" in g else 0
        summ.append({
            "pair": pair, "n": int(len(g)), "from": f"({a0:g},{b0:g})", "to": f"({a1:g},{b1:g})",
            "n_sham_start": int(len(sham_start)), "n_sham_end": int(len(sham_end)),
            "early_C_minus_sham_end": d, "early_C_minus_sham_end_lo": lo, "early_C_minus_sham_end_hi": hi,
            "k_pre_inactive": k_pre_rest, "k_post_unilateral": k_post_uni,
            "settle_time_used": 0, "note": note,
        })
        if len(cyc):
            for metric in ("C", "period_ms", "peak_err_deg", "width_flex_ms", "width_ext_ms"):
                if metric not in cyc.columns:
                    continue
                bands.append(_cycle_band(cyc, pair, 0, metric))
                sham_pair = sham_end["pair"].iloc[0] if len(sham_end) else ""
                if sham_pair:
                    bands.append(_cycle_band(cyc, sham_pair, 1, metric))
        # stationary endpoint from map
        if len(mpts):
            hit = mpts[np.isclose(mpts.i_flex, a1) & np.isclose(mpts.i_ext, b1)]
            if len(hit):
                r = hit.iloc[0]
                summ[-1]["stat_freq_median"] = r.get("freq_median")
                summ[-1]["stat_C_median"] = r.get("C_median")
                summ[-1]["stat_C_lo"] = r.get("C_lo")
                summ[-1]["stat_C_hi"] = r.get("C_hi")

    pd.DataFrame(early_rows).to_csv(run / "06_statistics" / "switch_early_group.csv", index=False)
    pd.DataFrame(summ).to_csv(run / "06_statistics" / "switch_summary.csv", index=False)
    if bands:
        pd.concat([b for b in bands if len(b)], ignore_index=True).to_csv(
            run / "06_statistics" / "switch_cycle_bands.csv", index=False)

    # phase exploratory: effect sizes only
    ph_p = run / "05_processed" / "phase_runs.csv"
    if ph_p.exists():
        ph = pd.read_csv(ph_p, low_memory=False)
        ph = _reclass_prefix(ph, "pre_")
        ph = _reclass_prefix(ph, "post_")
        ph.to_csv(run / "05_processed" / "phase_runs.csv", index=False)
        rows = []
        if "phase_sector" in ph.columns:
            for sec, g in ph.groupby("phase_sector"):
                rec = _ci_table(g, [c for c in ("early_C", "early_amp_flex", "early_amp_ext", "post_C", "post_freq_hz") if c in g.columns],
                                f"sector{int(sec)}")
                rec["phase_sector"] = int(sec)
                rec["n"] = int(len(g))
                rows.append(rec)
            # pairwise sector diffs on early_C, no p-value claim
            secs = sorted(ph["phase_sector"].unique())
            for i, s1 in enumerate(secs):
                for s2 in secs[i + 1:]:
                    a = ph[ph.phase_sector == s1]
                    b = ph[ph.phase_sector == s2]
                    if "early_C" in ph.columns:
                        d, lo, hi = mean_diff_ci(a["early_C"], b["early_C"])
                        rows.append({"tag": f"sector{int(s1)}-sector{int(s2)}", "metric": "early_C",
                                     "diff": d, "lo": lo, "hi": hi, "n": int(len(a) + len(b))})
        pd.DataFrame(rows).to_csv(run / "06_statistics" / "phase_exploratory.csv", index=False)
        write_json(run / "06_statistics" / "phase_note.json", {
            "status": "exploratory",
            "claim": "no conclusion about phase-of-switch from one uncorrected p; report CIs only",
        })

    write_json(run / "06_statistics" / "settle_choice.json", {
        "use_in_article": False,
        "chosen": None,
        "reason": "independent sham at endpoint (42,42) failed the previous rule; no new rule was frozen on train then tested",
        "note": "quantitative settle times and direction-speed claims removed from main results",
    })

    # representatives: nearest median early_C, lower seed
    reps = []
    for pair in main_pairs:
        g = rel[(rel["pair"] == pair) & (rel["sham"] == 0)]
        if g.empty or "early_C" not in g.columns:
            continue
        med = g["early_C"].median()
        gs = g.assign(dev=(g["early_C"] - med).abs()).sort_values(["dev", "noise_seed"])
        r = gs.iloc[0]
        reps.append({"pair": pair, "noise_seed": int(r["noise_seed"]), "trace": r.get("trace", ""),
                     "rule": "nearest median early_C, tie lower seed"})
    write_json(run / "06_statistics" / "representative_switches.json", {"points": reps})
    append_log(run, f"s11: pairs={len(summ)} settle_times=removed")


if __name__ == "__main__":
    main()
