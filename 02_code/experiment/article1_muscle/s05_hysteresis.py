"""05: Muscle hysteresis through the 5–8 pA onset boundary, not the 8–18 pA ceiling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import EQUIVALENCE, I_MAX, I_MIN, N_JOBS_DEFAULT, holm, incremental_jobs, write_json
from experiment.article1_muscle.sim import run_current_pair
from experiment.article1_muscle.stats import loop_area, loop_area_abs, mcnemar_p, paired_bootstrap_mean_delta, permutation_mean_abs_delta
from experiment.article1_muscle.windows import score_static_last5

TARGETS = [round(float(x), 2) for x in np.arange(5.0, 8.01, 0.5)]
SEEDS = list(range(44000, 44020))
HOLD_SEEDS = list(range(44100, 44112))
STAIR_SEEDS = list(range(44200, 44212))
STAIR_LEVELS = [4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]
STAIR_HOLD_MS = 8_000.0
PROTOCOLS = ("up", "down", "sham", "reset", "washout", "repeat_up")


def _clip(i):
    return float(np.clip(i, I_MIN, I_MAX))


def _current(protocol, target, t_ms, ramp_ms=15_000.0):
    t, i = float(t_ms), float(target)
    start_lo, start_hi = 4.0, 9.0
    if protocol == "up":
        if t < 10_000:
            return start_lo
        if t < 10_000 + ramp_ms:
            return _clip(start_lo + (i - start_lo) * (t - 10_000) / ramp_ms)
        return i
    if protocol == "down":
        if t < 10_000:
            return start_hi
        if t < 10_000 + ramp_ms:
            return _clip(start_hi + (i - start_hi) * (t - 10_000) / ramp_ms)
        return i
    if protocol == "repeat_up":
        if t < 10_000:
            return start_lo
        if t < 10_000 + ramp_ms:
            return _clip(start_lo + (i - start_lo) * (t - 10_000) / ramp_ms)
        if t < 10_000 + ramp_ms + 10_000:
            return i
        if t < 10_000 + 2 * ramp_ms + 10_000:
            return start_lo
        if t < 10_000 + 3 * ramp_ms + 10_000:
            return _clip(start_lo + (i - start_lo) * (t - (10_000 + 2 * ramp_ms + 10_000)) / ramp_ms)
        return i
    if protocol == "sham":
        return i
    if protocol == "reset":
        return 0.0 if t < 20_000 else i
    if protocol == "washout":
        if t < 15_000:
            return i
        if t < 35_000:
            return 0.0
        return i
    raise ValueError(protocol)


def worker(protocol, target, seed, ramp_ms):
    duration = 60_000.0 if protocol != "repeat_up" else 80_000.0

    def current_fn(t_ms):
        v = _current(protocol, target, t_ms, ramp_ms=float(ramp_ms))
        return v, v

    result = run_current_pair(current_fn, int(seed), duration, i_flex_nominal=target, i_ext_nominal=target)
    scored = score_static_last5(result)
    scored.update({"protocol": protocol, "i_target": float(target), "noise_seed": int(seed), "ramp_ms": float(ramp_ms), "duration_ms": duration})
    return scored


def worker_hold(target, ramp_ms, hold_ms, direction, seed):
    """Ramp and post-target hold are separate. The last 5 s lie inside the hold."""
    start = 4.0 if direction == "up" else 9.0
    pre = 10_000.0
    ramp_ms = float(ramp_ms)
    hold_ms = float(hold_ms)
    duration = pre + ramp_ms + hold_ms

    def current_fn(t_ms):
        if t_ms < pre:
            val = start
        elif t_ms < pre + ramp_ms:
            val = start + (t_ms - pre) / ramp_ms * (float(target) - start)
        else:
            val = float(target)
        return val, val

    result = run_current_pair(current_fn, int(seed), duration, i_flex_nominal=target, i_ext_nominal=target)
    scored = score_static_last5(result)
    scored.update(
        {
            "protocol": "hold",
            "i_target": float(target),
            "ramp_ms": ramp_ms,
            "hold_ms": hold_ms,
            "direction": direction,
            "noise_seed": int(seed),
            "duration_ms": duration,
        }
    )
    return scored


def _boundary_hold_target(run_dir: Path) -> float:
    path = run_dir / "05_processed" / "onset_curve.csv"
    if not path.exists():
        return float("nan")
    curve = pd.read_csv(path)
    sub = curve[(curve["i_stim"] >= 5.5) & (curve["i_stim"] <= 7.5)]
    if sub.empty:
        return float("nan")
    return float(sub.loc[(sub["p"] - 0.5).abs().idxmin(), "i_stim"])


def _stair_value(t_ms: float) -> float:
    up = STAIR_LEVELS
    down = list(reversed(STAIR_LEVELS[:-1]))
    seq = up + down
    idx = int(t_ms // STAIR_HOLD_MS)
    if idx >= len(seq):
        return seq[-1]
    return float(seq[idx])


def worker_stair(seed):
    duration = STAIR_HOLD_MS * (len(STAIR_LEVELS) * 2 - 1)

    def current_fn(t_ms):
        v = _stair_value(t_ms)
        return v, v

    result = run_current_pair(current_fn, int(seed), duration, i_flex_nominal=8.0, i_ext_nominal=8.0)
    rows = []
    seq = STAIR_LEVELS + list(reversed(STAIR_LEVELS[:-1]))
    for k, level in enumerate(seq):
        t1 = (k + 1) * STAIR_HOLD_MS
        t0 = t1 - 5_000.0
        from experiment.article1_muscle.windows import score_window

        scored = score_window(result, t0, t1, n_cycles_min=5)
        scored.update({"protocol": "staircase", "i_level": float(level), "leg": "up" if k < len(STAIR_LEVELS) else "down", "noise_seed": int(seed), "k": k})
        rows.append(scored)
    return rows


def _expand_stair(rows_nested):
    out = []
    for item in rows_nested:
        if isinstance(item, list):
            out.extend(item)
        else:
            out.append(item)
    return out


def main(run_dir: Path, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    jobs = []
    for t in TARGETS:
        for p in ("up", "down"):
            for ramp in (5_000.0, 15_000.0):
                for s in SEEDS:
                    jobs.append((p, t, s, ramp))
        for p in ("sham", "reset", "washout"):
            for s in SEEDS[:12]:
                jobs.append((p, t, s, 15_000.0))
        for s in HOLD_SEEDS:
            jobs.append(("repeat_up", t, s, 15_000.0))
    raw = incremental_jobs(jobs, worker, run_dir / "raw" / "hysteresis.csv", n_jobs, ("protocol", "i_target", "noise_seed", "ramp_ms"), chunk=max(8, n_jobs))
    raw.to_csv(run_dir / "05_processed" / "hysteresis.csv", index=False)
    hold_target = _boundary_hold_target(run_dir)
    hold_jobs = []
    if np.isfinite(hold_target):
        for ramp in (5_000.0, 15_000.0):
            for hold_ms in (5_000.0, 15_000.0, 30_000.0):
                for direction in ("up", "down"):
                    for s in HOLD_SEEDS:
                        hold_jobs.append((hold_target, ramp, hold_ms, direction, s))
    hold = (
        incremental_jobs(
            hold_jobs,
            worker_hold,
            run_dir / "raw" / "hysteresis_hold.csv",
            n_jobs,
            ("i_target", "ramp_ms", "hold_ms", "direction", "noise_seed"),
            chunk=max(8, n_jobs),
        )
        if hold_jobs
        else pd.DataFrame()
    )
    hold.to_csv(run_dir / "05_processed" / "hysteresis_hold.csv", index=False)

    main_ramp = raw[(raw["protocol"].isin(["up", "down"])) & (raw["ramp_ms"] == 15_000.0)]
    up = main_ramp[main_ramp["protocol"] == "up"]
    down = main_ramp[main_ramp["protocol"] == "down"]
    merged = up.merge(down, on=["i_target", "noise_seed"], suffixes=("_up", "_down"))
    rows = []
    for target, g in merged.groupby("i_target"):
        pmc = mcnemar_p(g["muscle_working_up"].to_numpy(), g["muscle_working_down"].to_numpy())
        d_p_boot = paired_bootstrap_mean_delta(g["muscle_working_up"].to_numpy(), g["muscle_working_down"].to_numpy())
        d_freq = paired_bootstrap_mean_delta(g["muscle_freq_hz_up"].to_numpy(), g["muscle_freq_hz_down"].to_numpy())
        d_phase = paired_bootstrap_mean_delta(g["muscle_phase_error_180_up"].to_numpy(), g["muscle_phase_error_180_down"].to_numpy())
        d_plv = paired_bootstrap_mean_delta(g["muscle_plv_up"].to_numpy(), g["muscle_plv_down"].to_numpy())
        d_co = paired_bootstrap_mean_delta(g["muscle_coactivation_up"].to_numpy(), g["muscle_coactivation_down"].to_numpy())
        amp_up = 0.5 * (g["muscle_amp_flex_up"] + g["muscle_amp_ext_up"])
        amp_down = 0.5 * (g["muscle_amp_flex_down"] + g["muscle_amp_ext_down"])
        d_amp = paired_bootstrap_mean_delta(amp_up.to_numpy(), amp_down.to_numpy())
        mean_amp = float(np.nanmean(np.concatenate([amp_up.to_numpy(), amp_down.to_numpy()])))
        rel_amp = d_amp["mean"] / max(mean_amp, 1e-12) if np.isfinite(d_amp["mean"]) else float("nan")
        rows.append(
            {
                "i_target": float(target),
                "n": int(len(g)),
                "p_up": float(g["muscle_working_up"].mean()),
                "p_down": float(g["muscle_working_down"].mean()),
                "k_up": int(g["muscle_working_up"].sum()),
                "k_down": int(g["muscle_working_down"].sum()),
                "delta_p": d_p_boot["mean"],
                "delta_p_ci_low": d_p_boot["ci_low"],
                "delta_p_ci_high": d_p_boot["ci_high"],
                "delta_freq": d_freq["mean"],
                "delta_freq_n": d_freq["n"],
                "delta_freq_ci_low": d_freq["ci_low"],
                "delta_freq_ci_high": d_freq["ci_high"],
                "delta_phase": d_phase["mean"],
                "delta_phase_n": d_phase["n"],
                "delta_phase_ci_low": d_phase["ci_low"],
                "delta_phase_ci_high": d_phase["ci_high"],
                "delta_amp": d_amp["mean"],
                "delta_amp_n": d_amp["n"],
                "delta_amp_ci_low": d_amp["ci_low"],
                "delta_amp_ci_high": d_amp["ci_high"],
                "delta_amp_rel": rel_amp,
                "delta_plv": d_plv["mean"],
                "delta_plv_ci_low": d_plv["ci_low"],
                "delta_plv_ci_high": d_plv["ci_high"],
                "delta_coact": d_co["mean"],
                "delta_coact_ci_low": d_co["ci_low"],
                "delta_coact_ci_high": d_co["ci_high"],
                "mcnemar_p": pmc,
                "p_ci_excludes_0": _ci_excludes_zero(d_p_boot["ci_low"], d_p_boot["ci_high"]),
                "freq_ci_outside_bound": _ci_outside(d_freq["ci_low"], d_freq["ci_high"], EQUIVALENCE["freq_hz"]),
                "phase_ci_outside_bound": _ci_outside(d_phase["ci_low"], d_phase["ci_high"], EQUIVALENCE["phase_error_deg"]),
                "amp_ci_outside_bound": _ci_outside(d_amp["ci_low"], d_amp["ci_high"], EQUIVALENCE["amp_rel"] * max(mean_amp, 1e-12)),
            }
        )
    cmp = pd.DataFrame(rows)
    if len(cmp):
        cmp["mcnemar_p_holm"] = holm(list(cmp["mcnemar_p"]))
        cmp["binary_confirmed"] = (
            (cmp["mcnemar_p_holm"] < 0.05)
            & (cmp["delta_p"].abs() >= EQUIVALENCE["p_muscle"])
            & cmp["p_ci_excludes_0"]
        )
    cmp.to_csv(run_dir / "05_processed" / "hysteresis_up_vs_down.csv", index=False)
    perm = permutation_mean_abs_delta(merged, "muscle_working_up", "muscle_working_down") if len(merged) else {}
    area = loop_area(cmp["i_target"].to_numpy(), cmp["p_up"].to_numpy(), cmp["p_down"].to_numpy()) if len(cmp) else float("nan")
    area_abs = loop_area_abs(cmp["i_target"].to_numpy(), cmp["p_up"].to_numpy(), cmp["p_down"].to_numpy()) if len(cmp) else float("nan")
    area_boot = _bootstrap_loop_area(merged) if len(merged) else {}
    binary_hit = bool(len(cmp) and cmp["binary_confirmed"].any())
    cont_hits = 0
    if len(cmp):
        cont_hits = int(cmp["freq_ci_outside_bound"].sum() + cmp["phase_ci_outside_bound"].sum() + cmp["amp_ci_outside_bound"].sum())
    continuous_hit = cont_hits >= 2
    primary_detected = bool(binary_hit or continuous_hit)
    hold_supports = _hold_still_differs(hold)
    detected = bool(primary_detected and hold_supports)

    stair_raw_path = run_dir / "raw" / "hysteresis_staircase.csv"
    if not stair_raw_path.exists():
        from joblib import Parallel, delayed

        nested = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(worker_stair)(s) for s in STAIR_SEEDS)
        stair = pd.DataFrame(_expand_stair(nested))
        stair.to_csv(stair_raw_path, index=False)
    else:
        stair = pd.read_csv(stair_raw_path)
    stair.to_csv(run_dir / "05_processed" / "hysteresis_staircase.csv", index=False)

    statement = (
        "hysteresis of muscle output was detected under the conditions tested"
        if detected
        else "hysteresis of muscle output was not detected under the conditions tested"
    )
    stats = {
        "hysteresis_detected": detected,
        "primary_protocol_exceeds_bounds": primary_detected,
        "hold_30s_still_differs": hold_supports,
        "hold_target_pA": hold_target,
        "hold_target_rule": "onset grid 5.5–7.5 pA, current whose empirical P is closest to 0.5",
        "permutation": perm,
        "loop_area_signed_p": area,
        "loop_area_abs_p": area_abs,
        "loop_area_bootstrap": area_boot,
        "n_targets": int(len(cmp)),
        "binary_targets_confirmed": int(cmp["binary_confirmed"].sum()) if len(cmp) and "binary_confirmed" in cmp.columns else 0,
        "continuous_ci_outside_bound_count": cont_hits,
        "up_vs_down": cmp.to_dict(orient="records"),
        "statement": statement,
        "forbidden_phrase_hysteresis_overcome": False,
        "decision_rule": (
            "Binary confirmation: |ΔP|>=0.10, paired bootstrap CI excludes 0, and Holm–McNemar p<0.05. "
            "Continuous confirmation: the paired CI lies entirely outside the frozen bound at two or more targets "
            "(0.15 Hz, 8 deg, or 10% of mean amplitude). "
            "The statement is positive only if that primary 15 s-ramp result is still present on the independent "
            "30 s hold at the onset-boundary current. A large p on two successful branches is not equivalence."
        ),
        "note": "Ceiling protocols 8–18 pA were not used. Ramp duration and post-target hold are varied separately.",
    }
    write_json(run_dir / "06_statistics" / "05_hysteresis.json", stats)
    return stats


def _ci_excludes_zero(lo, hi) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and (hi < 0.0 or lo > 0.0))


def _ci_outside(lo, hi, bound: float) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > bound or hi < -bound))


def _bootstrap_loop_area(merged: pd.DataFrame, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(20261003)
    seeds = merged["noise_seed"].unique()
    areas = []
    for _ in range(n_boot):
        pick = rng.choice(seeds, size=len(seeds), replace=True)
        parts = [merged[merged["noise_seed"] == s] for s in pick]
        boot = pd.concat(parts, ignore_index=True)
        g = boot.groupby("i_target").agg(p_up=("muscle_working_up", "mean"), p_down=("muscle_working_down", "mean"))
        areas.append(loop_area(g.index.to_numpy(), g["p_up"].to_numpy(), g["p_down"].to_numpy()))
    arr = np.asarray(areas, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_boot": n_boot}
    return {
        "mean": float(np.mean(arr)),
        "ci_low": float(np.percentile(arr, 2.5)),
        "ci_high": float(np.percentile(arr, 97.5)),
        "n_boot": n_boot,
    }


def _hold_still_differs(hold: pd.DataFrame) -> bool:
    """True only if the 30 s post-target hold still separates up and down beyond a frozen bound."""
    if hold is None or hold.empty or "hold_ms" not in hold.columns:
        return False
    sub = hold[np.isclose(hold["hold_ms"], 30_000.0)]
    if sub.empty:
        return False
    up = sub[sub["direction"] == "up"]
    down = sub[sub["direction"] == "down"]
    merged = up.merge(down, on=["noise_seed", "ramp_ms"], suffixes=("_up", "_down"))
    if merged.empty:
        return False
    for ramp, g in merged.groupby("ramp_ms"):
        d_p = paired_bootstrap_mean_delta(g["muscle_working_up"].to_numpy(), g["muscle_working_down"].to_numpy())
        d_f = paired_bootstrap_mean_delta(g["muscle_freq_hz_up"].to_numpy(), g["muscle_freq_hz_down"].to_numpy())
        if abs(d_p["mean"]) >= EQUIVALENCE["p_muscle"] and _ci_excludes_zero(d_p["ci_low"], d_p["ci_high"]):
            return True
        if _ci_outside(d_f["ci_low"], d_f["ci_high"], EQUIVALENCE["freq_hz"]):
            return True
        _ = ramp
    return False
