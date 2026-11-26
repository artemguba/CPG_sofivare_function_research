"""06: Step, prepulse and smooth ramp. Success is the muscle regime after the final current."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import I_MAX, I_MIN, LONG_DURATION_MS, N_JOBS_DEFAULT, holm, incremental_jobs, wilson_ci, write_json
from experiment.article1_muscle.sim import run_current_pair, save_force_csv
from experiment.article1_muscle.stats import mcnemar_p, paired_bootstrap_mean_delta
from experiment.article1_muscle.windows import event_times, kaplan_meier, sliding_windows

SEEDS = list(range(45000, 45020))
METHODS = ("control_step", "prepulse", "smooth_ramp")


def _clip(i):
    return float(np.clip(i, I_MIN, I_MAX))


def _profile(method, i_start, i_end, t_ms):
    t = float(t_ms)
    if method == "control_step":
        return i_start if t < 20_000 else i_end, 20_000.0
    if method == "prepulse":
        if t < 18_000:
            return i_start, 20_000.0
        if t < 20_000:
            return _clip(i_end + np.sign(i_end - i_start or 1) * 1.5), 20_000.0
        return i_end, 20_000.0
    if method == "smooth_ramp":
        t0, t1 = 15_000.0, 40_000.0
        if t < t0:
            return i_start, t1
        if t < t1:
            return i_start + (t - t0) / (t1 - t0) * (i_end - i_start), t1
        return i_end, t1
    raise ValueError(method)


def _pairs_from_map(agg: pd.DataFrame, onset: pd.DataFrame | None) -> tuple[list[tuple[float, float, int]], str]:
    """Diagonal pairs near the muscle boundary. No invented currents."""
    note = "pairs taken from the muscle map and the onset grid"
    curve = agg[np.isclose(agg["i_flex"], agg["i_ext"])].sort_values("i_flex")
    source = onset if onset is not None and len(onset) else None
    if source is not None:
        tab = source.rename(columns={"i_stim": "i"})[["i", "p"]].copy()
    elif len(curve):
        tab = curve.rename(columns={"i_flex": "i", "p_muscle": "p"})[["i", "p"]].copy()
    else:
        return [], "no diagonal muscle probabilities; strategies not run"
    tab = tab.sort_values("i")
    dest = tab[(tab["p"] > 0.20) & (tab["p"] < 0.90)]
    saturated = False
    if dest.empty:
        saturated = True
        dest = tab.iloc[[int((tab["p"] - 0.5).abs().to_numpy().argmin())]]
        note = "no current with 0.20 < P < 0.90; using the onset point closest to 0.5 and marking the control as possibly saturated"
    low = tab[tab["p"] <= 0.30]
    pairs = []
    for _, row in dest.iterrows():
        i_end = float(row["i"])
        if len(low):
            i_start = float(low.iloc[(low["i"] - i_end).abs().to_numpy().argmin()]["i"])
        else:
            below = tab[tab["i"] < i_end - 0.4]
            if below.empty:
                continue
            i_start = float(below.iloc[-1]["i"])
        if abs(i_end - i_start) < 0.4:
            continue
        expect_work = int(float(tab.loc[(tab["i"] - i_start).abs().idxmin(), "p"]) >= 0.80)
        key = (round(i_start, 2), round(i_end, 2), expect_work)
        if key not in pairs:
            pairs.append(key)
        if len(pairs) >= 2:
            break
    if saturated:
        note += " | control_may_be_saturated"
    return pairs[:2], note


def worker(method, i_start, i_end, seed, expect_pre_working):
    t_final = 40_000.0 if method == "smooth_ramp" else 20_000.0

    def current_fn(t_ms):
        val, _ = _profile(method, i_start, i_end, t_ms)
        return val, val

    result = run_current_pair(current_fn, int(seed), LONG_DURATION_MS, i_flex_nominal=i_end, i_ext_nominal=i_end)
    windows = sliding_windows(result, 0.0, LONG_DURATION_MS)
    pre = [w for w in windows if w["t_end_ms"] <= 15_000.0]
    if int(expect_pre_working) == 1:
        pre_ok = int(len(pre) >= 3 and all(int(w["muscle_working"]) == 1 for w in pre[-3:]))
    else:
        pre_ok = int(len(pre) >= 3 and all(int(w["muscle_working"]) == 0 for w in pre[-3:]))
    ev = event_times(windows, t_final, "muscle_working", LONG_DURATION_MS, True)
    held_to_end = int(ev["end_success"] == 1 and ev["relapse"] == 0 and ev["censored_stable"] == 0)
    i = np.asarray(result["I_flex"], dtype=float)
    effort = float(np.trapezoid(np.abs(np.diff(i, prepend=i[0])), result["t_ms"]))
    return {
        "method": method,
        "i_start": float(i_start),
        "i_end": float(i_end),
        "expect_pre_working": int(expect_pre_working),
        "noise_seed": int(seed),
        "duration_ms": LONG_DURATION_MS,
        "t_final_ms": t_final,
        "pre_established": pre_ok,
        "success_stable": held_to_end,
        "success_unconditional": held_to_end,
        "end_success": ev["end_success"],
        "relapse": ev["relapse"],
        "T_stable_ms": ev["t_stable_ms"],
        "censored": ev["censored_stable"],
        "control_effort": effort,
        "obs_horizon_ms": ev["obs_horizon_ms"],
    }


def main(run_dir: Path, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    agg = pd.read_csv(run_dir / "05_processed" / "static_map.csv")
    onset_path = run_dir / "05_processed" / "onset_curve.csv"
    onset = pd.read_csv(onset_path) if onset_path.exists() else None
    pairs, note = _pairs_from_map(agg, onset)
    jobs = [(m, a, b, s, exp) for a, b, exp in pairs for m in METHODS for s in SEEDS]
    raw = (
        incremental_jobs(
            jobs,
            worker,
            run_dir / "raw" / "strategies.csv",
            n_jobs,
            ("method", "i_start", "i_end", "noise_seed", "expect_pre_working"),
            chunk=max(6, n_jobs),
        )
        if jobs
        else pd.DataFrame()
    )
    if len(raw):
        raw.to_csv(run_dir / "05_processed" / "strategies.csv", index=False)
        _save_examples(run_dir, pairs)
    rows = []
    if len(raw):
        for (method, i_start, i_end), g in raw.groupby(["method", "i_start", "i_end"]):
            ctrl = raw[(raw["method"] == "control_step") & np.isclose(raw["i_start"], i_start) & np.isclose(raw["i_end"], i_end)]
            mrg = g.merge(ctrl, on=["i_start", "i_end", "noise_seed"], suffixes=("", "_ctrl"))
            pmc = mcnemar_p(mrg["success_stable"].to_numpy(), mrg["success_stable_ctrl"].to_numpy()) if len(mrg) else float("nan")
            delta = paired_bootstrap_mean_delta(mrg["success_stable_ctrl"].to_numpy(), mrg["success_stable"].to_numpy()) if len(mrg) else {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
            k = int(g["success_stable"].sum())
            n = int(len(g))
            lo, hi = wilson_ci(k, n)
            cond = g[g["pre_established"] == 1]
            kc, nc = int(cond["success_stable"].sum()) if len(cond) else 0, int(len(cond))
            clo, chi = wilson_ci(kc, nc)
            km = kaplan_meier(g["T_stable_ms"].fillna(g["obs_horizon_ms"]).to_numpy(), g["censored"].to_numpy())
            k_ctrl = int(ctrl["success_stable"].sum()) if len(ctrl) else 0
            n_ctrl = int(len(ctrl))
            informative = bool(n_ctrl and 0 < k_ctrl < n_ctrl)
            rows.append(
                {
                    "method": method,
                    "i_start": float(i_start),
                    "i_end": float(i_end),
                    "p_stable": k / n if n else float("nan"),
                    "k_stable": k,
                    "n": n,
                    "p_stable_ci_low": lo,
                    "p_stable_ci_high": hi,
                    "p_conditional": kc / nc if nc else float("nan"),
                    "k_conditional": kc,
                    "n_conditional": nc,
                    "p_conditional_ci_low": clo,
                    "p_conditional_ci_high": chi,
                    "p_control": k_ctrl / n_ctrl if n_ctrl else float("nan"),
                    "control_informative": int(informative),
                    "delta_vs_ctrl": delta["mean"],
                    "delta_ci_low": delta["ci_low"],
                    "delta_ci_high": delta["ci_high"],
                    "mcnemar_p": pmc,
                    "n_relapse": int(g["relapse"].sum()),
                    "effort_mean": float(g["control_effort"].mean()),
                    "rmst_ms": km.get("rmst"),
                    "n_censored": km.get("n_censored"),
                }
            )
    summ = pd.DataFrame(rows)
    if len(summ):
        summ["mcnemar_p_holm"] = np.nan
        contrast_idx = summ.index[summ["method"] != "control_step"]
        if len(contrast_idx):
            summ.loc[contrast_idx, "mcnemar_p_holm"] = holm([float(p) for p in summ.loc[contrast_idx, "mcnemar_p"]])
        contrast = summ["method"] != "control_step"
        summ["advantage_row"] = (
            contrast
            & (summ["control_informative"] == 1)
            & (summ["mcnemar_p_holm"] < 0.05)
            & (summ["delta_vs_ctrl"] > 0)
            & (summ["delta_ci_low"] > 0)
        )
    if len(summ):
        summ.to_csv(run_dir / "05_processed" / "strategies_vs_control.csv", index=False)
    advantage = bool(len(summ) and summ["advantage_row"].any())
    stats = {
        "pairs_pA": [{"i_start": a, "i_end": b, "expect_pre_working": e} for a, b, e in pairs],
        "selection_note": note,
        "profiles": list(METHODS),
        "control": "control_step",
        "advantage_vs_control": advantage,
        "null_result": not advantage,
        "label": "null result: no profile beat the step control on an informative boundary pair" if not advantage else "a shaped profile beat the step control",
        "primary_outcome": "muscle regime stable after the final current and held to the end of the observation, with relapses counted as failure",
        "methods": summ.to_dict(orient="records") if len(summ) else [],
    }
    write_json(run_dir / "06_statistics" / "06_strategies.json", stats)
    return stats


def _save_examples(run_dir: Path, pairs: list[tuple[float, float, int]]) -> None:
    if not pairs:
        return
    i_start, i_end, _ = pairs[0]
    for method in METHODS:
        t_final = 40_000.0 if method == "smooth_ramp" else 20_000.0

        def current_fn(t_ms, method=method):
            val, _ = _profile(method, i_start, i_end, t_ms)
            return val, val

        result = run_current_pair(current_fn, SEEDS[0], LONG_DURATION_MS, subsample_ms=1.0, i_flex_nominal=i_end, i_ext_nominal=i_end)
        save_force_csv(result, run_dir / "traces" / "strategies" / f"{method}_{i_start}_to_{i_end}.csv")
        _ = t_final
