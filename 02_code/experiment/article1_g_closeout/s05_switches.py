"""Switches: protocol, 401-sample early window, unique cycle keys, fixed-sigma 36-42."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import (
    N_FIXSIG, N_FIXSIG_SHAM, SEED_FIXSIG0, SIGMA_FIX, SRC_RUN, T_END_MS, T_SWITCH_MS,
    append_log, incremental_jobs, n_jobs_for_dt, write_json,
)
from experiment.article1_g_closeout.paths import load_npz, rel_trace
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.scoring import cycles_from_npz, early_raw_401
from experiment.article1_g_closeout.stats import apply_holm_by_protocol, bootstrap_median_ci, boot_seed, mean_diff_ci
from experiment.article1_g_final.jobs import job_switch
from experiment.article1_g_final.stats import finite

KEYS_SW = ("pair", "noise_seed", "dt_ms", "noise_mode", "sham")


def _noise_kind(sf0, se0, sf1, se1, i0f, i0e, i1f, i1e) -> str:
    i_chg = not (np.isclose(i0f, i1f) and np.isclose(i0e, i1e))
    s_chg = not (np.isclose(sf0, sf1) and np.isclose(se0, se1))
    if i_chg and s_chg:
        return "both"
    if i_chg:
        return "current_only_fixed_sigma"
    if s_chg:
        return "noise_only_fixed_current"
    return "sham"


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    src = pd.read_csv(SRC_RUN / "05_processed" / "switch_runs.csv", low_memory=False)
    src = src[~src["pair"].astype(str).str.startswith("fact_")].copy()
    src["trace"] = [rel_trace(v) for v in src["trace"].tolist()]
    src["intervention"] = [
        "relative_noise" if str(m) == "relative" and not int(sh)
        else ("sham" if int(sh) else str(m))
        for m, sh in zip(src["noise_mode"], src["sham"])
    ]

    # rebuild early + cycles from NPZ
    early_rows, cyc_rows, missing = [], [], []
    for rec in src.to_dict("records"):
        rec["cycles_path"] = ""  # unused JSON; cycles rebuilt from NPZ (see recover_cycles.py)
        z = load_npz(run, rec.get("trace", ""))
        t_sw = float(rec.get("t_switch_ms", T_SWITCH_MS) or T_SWITCH_MS)
        if z is None:
            missing.append(rec.get("trace"))
            continue
        er = early_raw_401(z["t_ms"], z["F_flex"], z["F_ext"], t_sw)
        early_rows.append({**{k: rec.get(k) for k in ("pair", "noise_seed", "sham", "noise_mode",
                           "i_flex_0", "i_ext_0", "i_flex_1", "i_ext_1", "trace")}, **er})
        cyc = cycles_from_npz(z["t_ms"], z["F_flex"], z["F_ext"], t_sw, T_END_MS)
        for c in cyc:
            cyc_rows.append({"pair": rec["pair"], "noise_seed": rec["noise_seed"], "sham": rec["sham"],
                             "noise_mode": rec["noise_mode"], "i_flex_1": rec["i_flex_1"], "i_ext_1": rec["i_ext_1"],
                             "control_type": "sham_end" if int(rec["sham"]) else "switch", **c})

    # new fixed-sigma 36↔42
    dt = 0.0125
    nj = n_jobs_for_dt(dt, n_jobs)
    sf = se = SIGMA_FIX[0]
    jobs = []
    for k in range(N_FIXSIG):
        jobs.append(("fixsig_fwd", 36.0, 36.0, 42.0, 42.0, SEED_FIXSIG0 + k, dt, str(run), 0, "absolute",
                     sf, se, sf, se, T_SWITCH_MS))
        jobs.append(("fixsig_rev", 42.0, 42.0, 36.0, 36.0, SEED_FIXSIG0 + k, dt, str(run), 0, "absolute",
                     sf, se, sf, se, T_SWITCH_MS))
    for a, b, tag in ((36.0, 36.0, "fixsig_sham_36"), (42.0, 42.0, "fixsig_sham_42")):
        for k in range(N_FIXSIG_SHAM):
            jobs.append((tag, a, b, a, b, SEED_FIXSIG0 + 1000 + k, dt, str(run), 1, "absolute",
                         sf, se, sf, se, T_SWITCH_MS))
    append_log(run, f"s05: fixsig jobs={len(jobs)}")
    new = incremental_jobs(jobs, job_switch, run / "raw" / "switch_fixsig.csv", nj, KEYS_SW,
                           key_pos=(0, 5, 6, 9, 8), chunk=16)
    if len(new):
        new["trace"] = [rel_trace(v) for v in new["trace"].tolist()]
        new["intervention"] = [
            "current_only_fixed_sigma" if not int(s) else "sham" for s in new["sham"]
        ]
        src = pd.concat([src, new], ignore_index=True, sort=False)
        for rec in new.to_dict("records"):
            z = load_npz(run, rec.get("trace", ""))
            t_sw = float(rec.get("t_switch_ms", T_SWITCH_MS) or T_SWITCH_MS)
            if z is None:
                continue
            er = early_raw_401(z["t_ms"], z["F_flex"], z["F_ext"], t_sw)
            early_rows.append({**{k: rec.get(k) for k in ("pair", "noise_seed", "sham", "noise_mode",
                               "i_flex_0", "i_ext_0", "i_flex_1", "i_ext_1", "trace")}, **er})
            cyc = cycles_from_npz(z["t_ms"], z["F_flex"], z["F_ext"], t_sw, T_END_MS)
            for c in cyc:
                cyc_rows.append({"pair": rec["pair"], "noise_seed": rec["noise_seed"], "sham": rec["sham"],
                                 "noise_mode": rec["noise_mode"], "i_flex_1": rec["i_flex_1"], "i_ext_1": rec["i_ext_1"],
                                 "control_type": "sham_end" if int(rec["sham"]) else "switch", **c})

    if "cycles_path" in src.columns:
        src["cycles_path"] = ""
    src.to_csv(run / "05_processed" / "switch_runs.csv", index=False)
    early = pd.DataFrame(early_rows)
    early.to_csv(run / "05_processed" / "switch_early_runs.csv", index=False)
    cyc = pd.DataFrame(cyc_rows)
    if len(cyc):
        cyc.to_csv(run / "05_processed" / "switch_cycles.csv", index=False)

    # protocol
    proto = []
    for pair, g in src.groupby("pair"):
        g0 = g[g.sham == 0] if "sham" in g.columns else g
        if g0.empty:
            g0 = g
        r = g0.iloc[0]
        proto.append({
            "pair": pair, "i_flex_0": r.get("i_flex_0"), "i_ext_0": r.get("i_ext_0"),
            "i_flex_1": r.get("i_flex_1"), "i_ext_1": r.get("i_ext_1"),
            "sigma_flex_0": r.get("noise_sigma_flex_0", r.get("noise_sigma_flex")),
            "sigma_ext_0": r.get("noise_sigma_ext_0", r.get("noise_sigma_ext")),
            "sigma_flex_1": r.get("noise_sigma_flex_1", r.get("noise_sigma_flex")),
            "sigma_ext_1": r.get("noise_sigma_ext_1", r.get("noise_sigma_ext")),
            "intervention": r.get("intervention"), "dt_ms": r.get("dt_ms"),
            "t_switch_ms": r.get("t_switch_ms", T_SWITCH_MS), "n": int(len(g0)),
            "seed0": int(g0["noise_seed"].min()) if "noise_seed" in g0 else None,
            "note": "relative_noise changes mean current AND noise amplitude" if r.get("intervention") == "relative_noise" else "",
        })
    pd.DataFrame(proto).to_csv(run / "06_statistics" / "switch_protocol.csv", index=False)

    # early contrasts vs sham of same endpoint AND same noise_mode
    contrasts, p_early = [], []
    switch_pairs = [p for p in early["pair"].unique() if not str(p).startswith("sham_")
                    and "sham" not in str(p)]
    for pair in switch_pairs:
        g = early[(early.pair == pair) & (early.sham.fillna(0).astype(int) == 0)]
        if g.empty:
            continue
        a1, b1 = float(g.i_flex_1.iloc[0]), float(g.i_ext_1.iloc[0])
        mode = str(g.noise_mode.iloc[0])
        sham = early[(early.sham.fillna(0).astype(int) == 1) & np.isclose(early.i_flex_1.fillna(early.i_flex_0), a1)
                     & np.isclose(early.i_ext_1.fillna(early.i_ext_0), b1) & (early.noise_mode == mode)]
        if sham.empty:
            sham = early[(early.sham.fillna(0).astype(int) == 1) & np.isclose(early.i_flex_0, a1)
                         & np.isclose(early.i_ext_0, b1) & (early.noise_mode == mode)]
        d, lo, hi = mean_diff_ci(g["early_C"], sham["early_C"]) if len(sham) else (np.nan, np.nan, np.nan)
        # two-sample z for holm (descriptive family uses holm on this primary)
        x, y = finite(g["early_C"]), finite(sham["early_C"]) if len(sham) else np.array([])
        if x.size >= 8 and y.size >= 8:
            se = np.sqrt(x.var(ddof=1) / x.size + y.var(ddof=1) / y.size)
            z = abs(x.mean() - y.mean()) / se if se > 0 else np.nan
            from math import erfc
            p = float(erfc(z / np.sqrt(2.0))) if np.isfinite(z) else np.nan
        else:
            p = np.nan
        p_early.append(p)
        proto_hit = [r for r in proto if r["pair"] == pair]
        protocol = str(proto_hit[0]["intervention"]) if proto_hit else str(g.get("intervention", pd.Series(["relative_noise"])).iloc[0] if "intervention" in g else "relative_noise")
        contrasts.append({"pair": pair, "metric": "early_C", "n_switch": int(len(g)), "n_sham": int(len(sham)),
                          "diff_mean": d, "lo": lo, "hi": hi, "p_unadj": p,
                          "protocol": protocol,
                          "sham_rule": "same endpoint currents and same noise_mode",
                          "na_reason": "" if np.isfinite(p) else "undefined p (too few finite early_C values); not entered as p=1",
                          "ci_note": "95% CI of mean difference is descriptive; Holm does not adjust this CI"})
    if contrasts:
        contrasts = apply_holm_by_protocol(contrasts)
        pd.DataFrame(contrasts).to_csv(run / "06_statistics" / "switch_early_contrasts.csv", index=False)

    # cycle bands unique key
    bands = []
    if len(cyc):
        for (pair, ctype), gg in cyc.groupby(["pair", "control_type"]):
            for metric in ("C", "period_ms", "peak_err_deg", "width_flex_ms", "width_ext_ms"):
                if metric not in gg.columns:
                    continue
                for ci, sub in gg.groupby("cycle_index"):
                    if "noise_seed" in sub.columns:
                        sub = sub.groupby("noise_seed", as_index=False).first()
                    med, lo, hi = bootstrap_median_ci(sub[metric].to_numpy(), seed=boot_seed(f"{pair}|{ctype}|{ci}|{metric}"))
                    bands.append({"transition": pair, "control_type": ctype, "cycle_index": int(ci),
                                  "metric": metric, "median": med, "lo": lo, "hi": hi, "n_runs": int(len(sub))})
        bdf = pd.DataFrame(bands)
        bdf = bdf.drop_duplicates(subset=["transition", "control_type", "cycle_index", "metric"], keep="last")
        bdf.to_csv(run / "06_statistics" / "switch_cycle_bands.csv", index=False)

    # stationary endpoints
    mpts = pd.read_csv(run / "05_processed" / "map_cells.csv") if (run / "05_processed" / "map_cells.csv").exists() else pd.DataFrame()
    stat_rows = []
    for rec in proto:
        if rec["intervention"] not in ("relative_noise", "current_only_fixed_sigma"):
            continue
        a1, b1 = rec["i_flex_1"], rec["i_ext_1"]
        hit = mpts[np.isclose(mpts.i_flex, a1) & np.isclose(mpts.i_ext, b1)] if len(mpts) else pd.DataFrame()
        # map is relative noise; comparable only if switch is relative_noise
        ok = rec["intervention"] == "relative_noise" and len(hit)
        stat_rows.append({
            "pair": rec["pair"], "i_flex_1": a1, "i_ext_1": b1,
            "stationary_available": int(bool(ok)),
            "stat_C_median": float(hit.iloc[0]["C_median"]) if ok else np.nan,
            "stat_freq_median": float(hit.iloc[0]["freq_median"]) if ok else np.nan,
            "reason": "" if ok else "no matching current+noise+metric definition (map is relative_noise only)",
        })
    pd.DataFrame(stat_rows).to_csv(run / "06_statistics" / "stationary_endpoints.csv", index=False)

    # onset special
    onset = src[src.pair == "onset_fwd"]
    write_json(run / "06_statistics" / "onset_note.json", {
        "onset_fwd": "(0,0)->(20,20) may be called rhythm onset from rest of both muscles",
        "onset_rev": "decay; high early C during joint decay is not a qualitative rhythm",
        "early_C_not_same_as_stationary_C": True,
        "n_missing_traces": len(missing),
    })
    write_json(run / "06_statistics" / "settle_choice.json", {
        "use_in_article": False,
        "reason": "no new settle rule frozen on train and passed independent sham+synthetic delays",
    })
    append_log(run, f"s05: switch n={len(src)} early={len(early)} missing_tr={len(missing)}")


if __name__ == "__main__":
    main()
