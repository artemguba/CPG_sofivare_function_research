"""New v7 confirmatory protocols: sham, established-state map, interventions, windows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiment.config import DT
from experiment.fullsys import build_fullsys
from experiment.ml_metrics import predict_ml_mode_fast
from experiment.stimulus import make_step_sequence_stimulus
from experiment.v7 import config as v7cfg
from experiment.v7.metrics_transient import (
    muscle_frequency_hz,
    muscle_jerk,
    sliding_m_dyn,
    steady_m,
)
from experiment.v7.sim_api import run_step_levels, run_transient_protocol
from experiment.article1_confirmatory import seeds as S


def _run_jobs_incremental(
    jobs: list[tuple],
    fn,
    path: Path,
    n_jobs: int,
    key_cols: tuple[str, ...],
    chunk: int = 20,
) -> pd.DataFrame:
    done: set[tuple] = set()
    if path.exists():
        prev = pd.read_csv(path)
        if not prev.empty and all(c in prev.columns for c in key_cols):
            def _norm(row: tuple) -> tuple:
                out = []
                for v in row:
                    if isinstance(v, float):
                        out.append(round(v, 4))
                    else:
                        out.append(v)
                return tuple(out)

            done = {_norm(tuple(row)) for row in prev[list(key_cols)].itertuples(index=False, name=None)}
    remaining = []
    for job in jobs:
        key = tuple(round(v, 4) if isinstance(v, float) else v for v in job)
        if key not in done:
            remaining.append(job)
    for i in range(0, len(remaining), chunk):
        batch = remaining[i : i + chunk]
        rows = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(fn)(*job) for job in batch)
        new_df = pd.DataFrame(rows)
        if path.exists() and path.stat().st_size > 0:
            new_df = pd.concat([pd.read_csv(path), new_df], ignore_index=True)
        new_df.to_csv(path, index=False)
        print(f"wrote {path.name}: {len(new_df)} rows", flush=True)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _piecewise_current(t_ms: float, segments: list[tuple[float, float, float, float]]) -> float:
    """Linear segments (t0, t1, i0, i1). Last value holds after the final t1."""
    i_val = segments[0][2]
    for t0, t1, i0, i1 in segments:
        if t_ms < t0:
            return i_val
        if t_ms <= t1:
            if t1 <= t0:
                return i1
            frac = (t_ms - t0) / (t1 - t0)
            return i0 + frac * (i1 - i0)
        i_val = i1
    return i_val


def _run_current_fn(
    seed: int,
    duration_ms: float,
    current_fn: Callable[[float, dict[str, Any]], float],
    noise_percent: float = v7cfg.DEFAULT_NOISE_PERCENT,
) -> dict[str, Any]:
    np.random.seed(seed)
    n_steps = int(duration_ms / DT)
    t = np.arange(n_steps) * DT
    i_stim = np.zeros(n_steps)
    f_flex = np.zeros(n_steps)
    f_ext = np.zeros(n_steps)
    system = build_fullsys(seed=seed, disabled=None)
    ctx: dict[str, Any] = {
        "t_ms": t,
        "i_stim": i_stim,
        "f_flex": f_flex,
        "f_ext": f_ext,
        "step": 0,
    }
    for i in range(n_steps):
        ctx["step"] = i
        i_val = float(current_fn(float(t[i]), ctx))
        noise_scale = max(abs(i_val), 1.0)
        noise = np.random.normal(0.0, noise_scale * noise_percent)
        val = i_val + noise
        iapp = np.zeros(4)
        iapp[[0, 1]] = val
        iapp[[2, 3]] = val
        system.step(DT, Iapp=iapp)
        i_stim[i] = i_val
        f_flex[i] = system.F_flex
        f_ext[i] = system.F_ext
    return {
        "t_ms": t,
        "I_stim": i_stim,
        "F_flex": f_flex,
        "F_ext": f_ext,
        "seed": seed,
        "duration_ms": duration_ms,
    }


def _m_on_window(t_ms: np.ndarray, f_flex: np.ndarray, f_ext: np.ndarray, t1: float, window_ms: float) -> float:
    t0 = t1 - window_ms
    mask = (t_ms >= t0) & (t_ms < t1)
    if np.count_nonzero(mask) < 50:
        return float("nan")
    stride = max(1, int(round(1.0 / DT)))
    tt = t_ms[mask][::stride]
    ff = f_flex[mask][::stride]
    fe = f_ext[mask][::stride]
    try:
        return float(predict_ml_mode_fast(tt, ff, fe, threshold=S.PRIMARY_M_TH)["plv"])
    except Exception:
        return float("nan")


def _success_and_settle(t_c: np.ndarray, m_dyn: np.ndarray, t_switch: float, t_end: float) -> dict[str, Any]:
    half = 0.5 * S.M_DYN_WINDOW_MS
    mask = (t_c >= t_switch + half) & (t_c < t_end) & np.isfinite(m_dyn)
    censored = True
    t_settle = float("nan")
    success = False
    if np.any(mask):
        t_seg = t_c[mask]
        m_seg = m_dyn[mask]
        need = max(1, int(round(S.SUCCESS_HOLD_MS / 5.0)))
        high = m_seg >= S.PRIMARY_M_TH
        run = 0
        start_idx = None
        for i, ok in enumerate(high):
            if ok:
                if run == 0:
                    start_idx = i
                run += 1
                if run >= need:
                    success = True
                    t_settle = float(t_seg[start_idx] - t_switch)
                    censored = False
                    break
            else:
                run = 0
                start_idx = None
    return {
        "success": bool(success),
        "T_settle_ms": t_settle,
        "censored": bool(censored),
        "censor_time_ms": float(t_end - t_switch),
        "settle_event": bool(success),
    }


def _precondition_pass(m_vals: list[float], f_now: float, f_prev: float) -> bool:
    if len(m_vals) < 20:
        return False
    recent = np.asarray(m_vals[-20:], dtype=float)
    if not np.all(np.isfinite(recent)):
        return False
    if np.any(recent < S.PRIMARY_M_TH):
        return False
    if float(np.ptp(recent)) > S.PRECONDITION_RANGE_MAX:
        return False
    if abs(float(recent[-1] - recent[0])) > S.PRECONDITION_TREND_MAX:
        return False
    if not np.isfinite(f_now) or f_now < S.PRECONDITION_FREQ_MIN_HZ:
        return False
    denom = max(f_now, S.PRECONDITION_FREQ_MIN_HZ)
    if np.isfinite(f_prev) and abs(f_now - f_prev) / denom > S.PRECONDITION_FREQ_REL_MAX:
        return False
    return True


def run_sham_or_excursion(i1: float, i2: float, seed: int) -> dict[str, Any]:
    result = run_transient_protocol(i1=i1, i2=i2, seed=seed)
    t_ms = result["t_ms"]
    f_flex = result["F_flex"]
    f_ext = result["F_ext"]
    m1 = _m_on_window(t_ms, f_flex, f_ext, 4000.0, 1000.0)
    m3 = _m_on_window(t_ms, f_flex, f_ext, 10000.0, 1000.0)
    delta = m3 - m1
    return {
        "seed": int(seed),
        "i1": float(i1),
        "i2": float(i2),
        "condition_id": "sham" if abs(i2 - i1) < 1e-9 else "excursion",
        "M_phase1": m1,
        "M_phase3": m3,
        "delta_M": delta,
        "H_signed": delta,
        "H_abs": abs(delta) if np.isfinite(delta) else float("nan"),
        "frequency_phase1": muscle_frequency_hz(t_ms, f_flex, 3000.0, 4000.0),
        "frequency_phase3": muscle_frequency_hz(t_ms, f_flex, 9000.0, 10000.0),
        "jerk_I1_to_I2": muscle_jerk(t_ms, f_flex, f_ext, 4000.0),
        "m_ood_warning": bool(max(i1, i2) >= 20.0),
        "valid_trace": bool(np.isfinite(m1) and np.isfinite(m3)),
        "exclusion_reason": "" if (np.isfinite(m1) and np.isfinite(m3)) else "non_finite_phase_M",
    }


def run_hysteresis_block(out_dir: Path, run_id: str, n_jobs: int = -1) -> pd.DataFrame:
    raw = out_dir / "raw" / "v7_hysteresis"
    raw.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, float, float, int]] = []
    for i1 in S.HYSTERESIS_I1:
        for seed in S.CONFIRMATORY_HYSTERESIS_SEEDS:
            jobs.append(("confirmatory", i1, S.I_HIGH, seed))
            jobs.append(("confirmatory", i1, i1, seed))
        for seed in S.EXPLORATORY_HYSTERESIS_SEEDS:
            jobs.append(("exploratory_sham_pair", i1, i1, seed))

    def _one(split: str, i1: float, i2: float, seed: int) -> dict[str, Any]:
        row = run_sham_or_excursion(i1, i2, seed)
        row["run_id"] = run_id
        row["protocol_id"] = "v7_paired_hysteresis_sham"
        row["split"] = split
        return row

    path = raw / "sham_control_per_seed.csv"
    df = _run_jobs_incremental(jobs, _one, path, n_jobs, key_cols=("split", "i1", "i2", "seed"))
    return df


def run_established_transition(
    i_start: float,
    i_end: float,
    seed: int,
) -> dict[str, Any]:
    check_ms = 50.0
    min_hold = 2_000.0
    max_pre = S.MAX_PRECONDITION_MS
    post = S.POST_OBSERVE_MS
    duration = max_pre + post
    m_checks: list[float] = []
    t_ready = float("nan")
    switched = {"done": False, "t": max_pre}

    def current_fn(t_ms: float, ctx: dict[str, Any]) -> float:
        if switched["done"]:
            return i_end
        if t_ms + 1e-9 >= max_pre:
            switched["done"] = True
            switched["t"] = max_pre
            return i_end
        if t_ms >= min_hold:
            step = int(ctx["step"])
            if step > 0 and abs((t_ms % check_ms) - 0.0) < DT * 1.5:
                t_arr = ctx["t_ms"][: step + 1]
                m = _m_on_window(t_arr, ctx["f_flex"][: step + 1], ctx["f_ext"][: step + 1], t_ms, S.M_DYN_WINDOW_MS)
                m_checks.append(m)
                f_now = muscle_frequency_hz(t_arr, ctx["f_flex"][: step + 1], t_ms - 1000.0, t_ms)
                f_prev = muscle_frequency_hz(t_arr, ctx["f_flex"][: step + 1], t_ms - 2000.0, t_ms - 1000.0)
                if _precondition_pass(m_checks, f_now, f_prev):
                    switched["done"] = True
                    switched["t"] = t_ms
                    return i_end
        return i_start

    result = _run_current_fn(seed, duration, current_fn)
    t_switch = float(switched["t"])
    sliding = sliding_m_dyn(result["t_ms"], result["F_flex"], result["F_ext"], threshold=S.PRIMARY_M_TH)
    settle = _success_and_settle(sliding["t_center_ms"], sliding["M_dyn"], t_switch, t_switch + post)
    m_pre = steady_m(sliding["t_center_ms"], sliding["M_dyn"], t_switch, phase_start_ms=max(0.0, t_switch - 1000.0))
    m_post = steady_m(
        sliding["t_center_ms"],
        sliding["M_dyn"],
        t_switch + post,
        phase_start_ms=t_switch,
    )
    pre_pass = bool(np.isfinite(t_ready := t_switch) and t_switch < max_pre - 1e-6 and m_pre >= S.PRIMARY_M_TH)
    drop = float(m_pre - m_post) if np.isfinite(m_pre) and np.isfinite(m_post) else float("nan")
    # t_ready unused except as alias; keep precondition from adaptive switch
    _ = t_ready
    return {
        "seed": int(seed),
        "I_start": float(i_start),
        "I_target": float(i_end),
        "t_switch_ms": t_switch,
        "precondition_pass": pre_pass,
        "stationary_start": pre_pass,
        "M_pre": float(m_pre),
        "M_post": float(m_post),
        "delta_M": float(m_post - m_pre) if np.isfinite(m_pre) and np.isfinite(m_post) else float("nan"),
        "M_drop": drop,
        "jerk": muscle_jerk(result["t_ms"], result["F_flex"], result["F_ext"], t_switch),
        **settle,
        "valid_trace": True,
        "exclusion_reason": "" if pre_pass else "precondition_failed",
    }


def run_transition_map(out_dir: Path, run_id: str, n_jobs: int = -1) -> pd.DataFrame:
    raw = out_dir / "raw" / "v7_transitions"
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [
        (i_s, i_e, seed)
        for i_s in S.TRANSITION_LEVELS
        for i_e in S.TRANSITION_LEVELS
        for seed in S.TRANSITION_SEEDS
    ]

    def _one(i_s: float, i_e: float, seed: int) -> dict[str, Any]:
        row = run_established_transition(i_s, i_e, seed)
        row["run_id"] = run_id
        row["protocol_id"] = "v7_established_5x5"
        row["split"] = "confirmatory"
        row["point_id"] = f"5x5:{i_s:.2f}->{i_e:.2f}:{seed}"
        return row

    df = _run_jobs_incremental(
        jobs,
        _one,
        raw / "transition_per_seed.csv",
        n_jobs,
        key_cols=("I_start", "I_target", "seed"),
        chunk=10,
    )
    (raw / "transition_protocol_manifest.json").write_text(
        json.dumps(
            {
                "levels": list(S.TRANSITION_LEVELS),
                "n_seeds": len(S.TRANSITION_SEEDS),
                "seeds": S.TRANSITION_SEEDS,
                "max_precondition_ms": S.MAX_PRECONDITION_MS,
                "post_observe_ms": S.POST_OBSERVE_MS,
                "success_hold_ms": S.SUCCESS_HOLD_MS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return df


def _intervention_segments(target: float, strategy: str) -> tuple[list[tuple[float, float, float, float]], float, float]:
    """Return linear segments, t_eval_start, duration."""
    i_high = S.I_HIGH
    if strategy == "control":
        segs = [(0.0, 1000.0, 0.0, 0.0), (1000.0, 17_000.0, target, target)]
        return segs, 7000.0, 17_000.0
    preamble = [
        (0.0, 1000.0, 0.0, 0.0),
        (1000.0, 4000.0, target, target),
        (4000.0, 7000.0, i_high, i_high),
    ]
    approach = S.FAVORABLE_APPROACH[target]
    if strategy == "direct":
        segs = preamble + [(7000.0, 17_000.0, target, target)]
        return segs, 7000.0, 17_000.0
    if strategy == "reset":
        segs = preamble + [
            (7000.0, 7000.0 + S.RESET_HOLD_MS, 0.0, 0.0),
            (7000.0 + S.RESET_HOLD_MS, 19_000.0, target, target),
        ]
        return segs, 7000.0 + S.RESET_HOLD_MS, 19_000.0
    if strategy == "ramp":
        segs = preamble + [
            (7000.0, 7000.0 + S.RAMP_MS, i_high, target),
            (7000.0 + S.RAMP_MS, 17_000.0, target, target),
        ]
        return segs, 7000.0 + S.RAMP_MS, 17_000.0
    if strategy == "history_aware":
        if approach == "from_below":
            segs = preamble + [
                (7000.0, 8000.0, 0.0, 0.0),
                (8000.0, 18_000.0, target, target),
            ]
            return segs, 8000.0, 18_000.0
        segs = preamble + [
            (7000.0, 8000.0, S.I_ABOVE, S.I_ABOVE),
            (8000.0, 18_000.0, target, target),
        ]
        return segs, 8000.0, 18_000.0
    raise ValueError(strategy)


def run_intervention(target: float, strategy: str, seed: int) -> dict[str, Any]:
    if strategy == "closed_loop":
        target_after = 7000.0
        duration = 17_000.0
        nudge_until = {"t": -1.0, "i": target}

        def current_fn(t_ms: float, ctx: dict[str, Any]) -> float:
            if t_ms < 1000.0:
                return 0.0
            if t_ms < 4000.0:
                return target
            if t_ms < 7000.0:
                return S.I_HIGH
            if t_ms < nudge_until["t"]:
                return nudge_until["i"]
            if t_ms >= 8000.0:
                step = int(ctx["step"])
                if step > 0 and abs((t_ms % 50.0)) < DT * 1.5:
                    m = _m_on_window(
                        ctx["t_ms"][: step + 1],
                        ctx["f_flex"][: step + 1],
                        ctx["f_ext"][: step + 1],
                        t_ms,
                        S.M_DYN_WINDOW_MS,
                    )
                    if np.isfinite(m) and m < S.PRIMARY_M_TH:
                        side = 1.0 if S.FAVORABLE_APPROACH[target] == "from_above" else -1.0
                        nudge_until["i"] = target + side * S.CLOSED_LOOP_NUDGE_PA
                        nudge_until["t"] = t_ms + S.CLOSED_LOOP_NUDGE_MS
                        return nudge_until["i"]
            return target

        result = _run_current_fn(seed, duration, current_fn)
        t_eval = target_after
    else:
        segs, t_eval, duration = _intervention_segments(target, strategy)

        def current_fn(t_ms: float, ctx: dict[str, Any]) -> float:
            return _piecewise_current(t_ms, segs)

        result = _run_current_fn(seed, duration, current_fn)

    sliding = sliding_m_dyn(result["t_ms"], result["F_flex"], result["F_ext"], threshold=S.PRIMARY_M_TH)
    settle = _success_and_settle(sliding["t_center_ms"], sliding["M_dyn"], t_eval, duration)
    m_pre = steady_m(sliding["t_center_ms"], sliding["M_dyn"], t_eval, phase_start_ms=max(0.0, t_eval - 1000.0))
    m_post = steady_m(sliding["t_center_ms"], sliding["M_dyn"], duration, phase_start_ms=duration - 1000.0)
    dose = float(np.trapezoid(np.abs(result["I_stim"] - target), result["t_ms"]) / 1000.0)
    i_path = result["I_stim"][::10]
    m_path = np.interp(
        result["t_ms"][::10],
        sliding["t_center_ms"],
        sliding["M_dyn"],
        left=np.nan,
        right=np.nan,
    )
    finite = np.isfinite(i_path) & np.isfinite(m_path)
    loop_signed = (
        float(np.trapezoid(m_path[finite], i_path[finite])) if finite.sum() > 3 else float("nan")
    )
    return {
        "seed": int(seed),
        "I_target": float(target),
        "strategy": strategy,
        "condition_id": strategy,
        "direction": S.FAVORABLE_APPROACH.get(target, ""),
        "M_pre": float(m_pre),
        "M_post": float(m_post),
        "delta_M": float(m_post - m_pre) if np.isfinite(m_pre) and np.isfinite(m_post) else float("nan"),
        "success": settle["success"],
        "T_settle_ms": settle["T_settle_ms"],
        "censored": settle["censored"],
        "censor_time_ms": settle["censor_time_ms"],
        "jerk": muscle_jerk(result["t_ms"], result["F_flex"], result["F_ext"], t_eval),
        "control_dose": dose,
        "loop_area_signed": loop_signed,
        "loop_area_abs": abs(loop_signed) if np.isfinite(loop_signed) else float("nan"),
        "valid_trace": True,
        "exclusion_reason": "",
    }


def run_interventions(out_dir: Path, run_id: str, n_jobs: int = -1, confirmatory_only: bool = False) -> pd.DataFrame:
    raw = out_dir / "raw" / "v7_interventions"
    raw.mkdir(parents=True, exist_ok=True)
    strategies = ("direct", "reset", "ramp", "history_aware", "closed_loop", "control")
    jobs: list[tuple[str, float, str, int]] = []
    if not confirmatory_only:
        for target in S.INTERVENTION_TARGETS:
            for strategy in strategies:
                for seed in S.INTERVENTION_DEV_SEEDS:
                    jobs.append(("development", target, strategy, seed))
    for target in S.INTERVENTION_TARGETS:
        for strategy in strategies:
            for seed in S.INTERVENTION_CONF_SEEDS:
                jobs.append(("confirmatory", target, strategy, seed))

    def _one(split: str, target: float, strategy: str, seed: int) -> dict[str, Any]:
        row = run_intervention(target, strategy, seed)
        row["run_id"] = run_id
        row["protocol_id"] = "v7_hysteresis_interventions"
        row["split"] = split
        return row

    (raw / "controller_manifest.json").write_text(
        json.dumps(
            {
                "favorable_approach": S.FAVORABLE_APPROACH,
                "locked_from": "exploratory_dense_400seed_before_confirmatory",
                "closed_loop_nudge_pA": S.CLOSED_LOOP_NUDGE_PA,
                "closed_loop_nudge_ms": S.CLOSED_LOOP_NUDGE_MS,
                "ramp_ms": S.RAMP_MS,
                "reset_hold_ms": S.RESET_HOLD_MS,
                "development_seeds": S.INTERVENTION_DEV_SEEDS,
                "confirmatory_seeds": S.INTERVENTION_CONF_SEEDS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    df = _run_jobs_incremental(
        jobs,
        _one,
        raw / "hysteresis_interventions_per_seed.csv",
        n_jobs,
        key_cols=("split", "I_target", "strategy", "seed"),
        chunk=8,
    )
    return df


def run_window_ood(out_dir: Path, run_id: str, n_jobs: int = -1) -> pd.DataFrame:
    raw = out_dir / "raw" / "v7_windows"
    raw.mkdir(parents=True, exist_ok=True)
    currents = (3.0, 10.0, 14.0, 19.0, 20.0, 30.0, 50.0, 70.0, 90.0)
    windows = (1000.0, 2000.0, 5000.0)
    hold_ms = 8000.0
    jobs = [(i_val, seed) for i_val in currents for seed in S.WINDOW_OOD_SEEDS]

    def _one(i_val: float, seed: int) -> list[dict[str, Any]]:
        result = run_step_levels([(0.0, float(i_val))], seed=seed, duration_ms=hold_ms)
        rows = []
        for win in windows:
            m = _m_on_window(result["t_ms"], result["F_flex"], result["F_ext"], hold_ms, win)
            rows.append(
                {
                    "run_id": run_id,
                    "protocol_id": "v7_window_ood",
                    "seed": seed,
                    "I_pA": i_val,
                    "window_ms": win,
                    "M": m,
                    "ood": i_val > 20.0,
                    "valid_domain": i_val <= 20.0,
                }
            )
        return rows

    done_pairs: set[tuple] = set()
    win_path = raw / "window_length_validation.csv"
    if win_path.exists():
        prev = pd.read_csv(win_path)
        if not prev.empty:
            done_pairs = {tuple(r) for r in prev[["I_pA", "seed"]].drop_duplicates().itertuples(index=False, name=None)}
    remaining = [job for job in jobs if job not in done_pairs]
    for i in range(0, len(remaining), 15):
        batch = remaining[i : i + 15]
        nested = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(_one)(*job) for job in batch)
        new_df = pd.DataFrame([row for block in nested for row in block])
        if win_path.exists() and win_path.stat().st_size > 0:
            new_df = pd.concat([pd.read_csv(win_path), new_df], ignore_index=True)
        new_df.to_csv(win_path, index=False)
    df = pd.read_csv(win_path) if win_path.exists() else pd.DataFrame()
    ood = df[df["window_ms"] == 5000.0].copy()
    ood.to_csv(raw / "ood_validation.csv", index=False)
    return df
