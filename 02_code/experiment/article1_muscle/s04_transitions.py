"""04: Muscle transitions. Pairs are real map points; pre-state required; windows start after the switch."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import FROM_REST_PRE_MS, LONG_DURATION_MS, N_JOBS_DEFAULT, incremental_jobs, wilson_ci, write_json
from experiment.article1_muscle.geometry import pick_point
from experiment.article1_muscle.sim import run_current_pair, save_force_csv
from experiment.article1_muscle.windows import event_times, kaplan_meier, sliding_windows

REST_SEEDS = list(range(43000, 43012))
PAIR_SEEDS = list(range(43100, 43112))
PRE_MS = 30_000.0


def _nanmean(values) -> float:
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if x.size else float("nan")


def _established(windows: list[dict], t_switch: float, want_working: int) -> int:
    pre = [w for w in windows if float(w["t_end_ms"]) <= t_switch + 1e-6]
    if len(pre) < 3:
        return 0
    tail = pre[-3:]
    return int(all(int(w.get("muscle_working", 0)) == want_working for w in tail))


def _tail_metrics(windows: list[dict], n: int = 3) -> dict[str, float]:
    tail = windows[-n:] if windows else []
    return {
        "freq": _nanmean(w.get("muscle_freq_hz", np.nan) for w in tail),
        "amp": _nanmean(0.5 * (float(w.get("muscle_amp_flex", np.nan)) + float(w.get("muscle_amp_ext", np.nan))) for w in tail),
        "plv": _nanmean(w.get("muscle_plv", np.nan) for w in tail),
        "phase_error": _nanmean(w.get("muscle_phase_error_180", np.nan) for w in tail),
        "coact": _nanmean(w.get("muscle_coactivation", np.nan) for w in tail),
    }


def worker_from_rest(i_flex, i_ext, seed):
    def current_fn(t_ms):
        if t_ms < FROM_REST_PRE_MS:
            return 0.0, 0.0
        return float(i_flex), float(i_ext)

    result = run_current_pair(current_fn, int(seed), LONG_DURATION_MS, i_flex_nominal=i_flex, i_ext_nominal=i_ext)
    windows = sliding_windows(result, 0.0, LONG_DURATION_MS)
    pre_ok = _established(windows, FROM_REST_PRE_MS, 0)
    ev = event_times(windows, FROM_REST_PRE_MS, "muscle_working", LONG_DURATION_MS, True)
    if not pre_ok:
        ev = {**ev, "t_first_entry_ms": float("nan"), "t_stable_ms": float("nan"), "censored_first": 1, "censored_stable": 1, "excluded_unestablished_pre": 1}
    post = [w for w in windows if float(w["t_start_ms"]) >= FROM_REST_PRE_MS]
    pre = [w for w in windows if float(w["t_end_ms"]) <= FROM_REST_PRE_MS]
    return {
        "protocol": "from_rest",
        "transition_type": "out_to_work",
        "i_flex_start": 0.0,
        "i_ext_start": 0.0,
        "i_flex_end": float(i_flex),
        "i_ext_end": float(i_ext),
        "noise_seed": int(seed),
        "duration_ms": LONG_DURATION_MS,
        "t_switch_ms": FROM_REST_PRE_MS,
        "pre_established": pre_ok,
        "muscle_working_end": int(post[-1]["muscle_working"]) if post else 0,
        **{f"pre_{k}": v for k, v in _tail_metrics(pre).items()},
        **{f"post_{k}": v for k, v in _tail_metrics(post).items()},
        **ev,
    }


def worker_pair(i_flex_start, i_ext_start, i_flex_end, i_ext_end, seed, kind):
    target_on = kind != "work_to_out"
    want_pre = 0 if kind == "out_to_work" else 1

    def current_fn(t_ms):
        if t_ms < PRE_MS:
            return float(i_flex_start), float(i_ext_start)
        return float(i_flex_end), float(i_ext_end)

    result = run_current_pair(current_fn, int(seed), LONG_DURATION_MS, i_flex_nominal=i_flex_end, i_ext_nominal=i_ext_end)
    windows = sliding_windows(result, 0.0, LONG_DURATION_MS)
    pre_ok = _established(windows, PRE_MS, want_pre)
    ev = event_times(windows, PRE_MS, "muscle_working", LONG_DURATION_MS, target_on)
    if not pre_ok:
        ev = {**ev, "t_first_entry_ms": float("nan"), "t_stable_ms": float("nan"), "censored_first": 1, "censored_stable": 1, "excluded_unestablished_pre": 1}
    pre = [w for w in windows if float(w["t_end_ms"]) <= PRE_MS]
    post = [w for w in windows if float(w["t_start_ms"]) >= PRE_MS]
    pre_m = _tail_metrics(pre)
    post_m = _tail_metrics(post)
    return {
        "protocol": "pair",
        "kind": kind,
        "transition_type": kind,
        "i_flex_start": float(i_flex_start),
        "i_ext_start": float(i_ext_start),
        "i_flex_end": float(i_flex_end),
        "i_ext_end": float(i_ext_end),
        "noise_seed": int(seed),
        "duration_ms": LONG_DURATION_MS,
        "t_switch_ms": PRE_MS,
        "pre_established": pre_ok,
        "muscle_working_end": int(post[-1]["muscle_working"]) if post else 0,
        **{f"pre_{k}": v for k, v in pre_m.items()},
        **{f"post_{k}": v for k, v in post_m.items()},
        "delta_freq": post_m["freq"] - pre_m["freq"] if np.isfinite(post_m["freq"]) and np.isfinite(pre_m["freq"]) else float("nan"),
        "delta_amp": post_m["amp"] - pre_m["amp"] if np.isfinite(post_m["amp"]) and np.isfinite(pre_m["amp"]) else float("nan"),
        "delta_plv": post_m["plv"] - pre_m["plv"] if np.isfinite(post_m["plv"]) and np.isfinite(pre_m["plv"]) else float("nan"),
        "delta_phase_error": post_m["phase_error"] - pre_m["phase_error"] if np.isfinite(post_m["phase_error"]) and np.isfinite(pre_m["phase_error"]) else float("nan"),
        "delta_coact": post_m["coact"] - pre_m["coact"] if np.isfinite(post_m["coact"]) and np.isfinite(pre_m["coact"]) else float("nan"),
        **ev,
    }


def _summ(df: pd.DataFrame, name: str) -> dict:
    if df.empty:
        return {"name": name, "n": 0}
    use = df[df["pre_established"] == 1] if "pre_established" in df.columns else df
    n = int(len(use))
    if n == 0:
        return {"name": name, "n": 0, "n_excluded_unestablished": int((df["pre_established"] == 0).sum())}
    km_first = kaplan_meier(use["t_first_entry_ms"].to_numpy(), use["censored_first"].to_numpy())
    km_st = kaplan_meier(use["t_stable_ms"].fillna(use["obs_horizon_ms"]).to_numpy(), use["censored_stable"].to_numpy())
    k_end = int(use["end_success"].sum())
    lo, hi = wilson_ci(k_end, n)
    return {
        "name": name,
        "n": n,
        "k_end": k_end,
        "p_end": k_end / n,
        "p_end_ci_low": lo,
        "p_end_ci_high": hi,
        "n_excluded_unestablished": int((df["pre_established"] == 0).sum()) if "pre_established" in df.columns else 0,
        "n_censored_stable": int(use["censored_stable"].sum()),
        "km_first": {k: v for k, v in km_first.items() if k not in {"times", "survival"}},
        "km_stable": {k: v for k, v in km_st.items() if k not in {"times", "survival"}},
        "mean_delta_freq": float(np.nanmean(use["delta_freq"])) if "delta_freq" in use.columns else float("nan"),
        "mean_delta_amp": float(np.nanmean(use["delta_amp"])) if "delta_amp" in use.columns else float("nan"),
        "mean_delta_plv": float(np.nanmean(use["delta_plv"])) if "delta_plv" in use.columns else float("nan"),
    }


def _same_point(a: tuple[float, float] | None, b: tuple[float, float] | None) -> bool:
    if a is None or b is None:
        return True
    return abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6


def _save_example(run_dir: Path, kind: str, start: tuple[float, float], end: tuple[float, float], t_switch: float) -> None:
    def current_fn(t_ms):
        if t_ms < t_switch:
            return start
        return end

    result = run_current_pair(
        current_fn,
        PAIR_SEEDS[0],
        LONG_DURATION_MS,
        i_flex_nominal=end[0],
        i_ext_nominal=end[1],
        subsample_ms=1.0,
    )
    save_force_csv(
        result,
        run_dir / "traces" / "transitions" / f"{kind}_{start[0]}_{start[1]}_to_{end[0]}_{end[1]}.csv",
    )


def main(run_dir: Path, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    agg = pd.read_csv(run_dir / "05_processed" / "static_map.csv")
    center = pick_point(agg, "center") or pick_point(agg, "interior")
    boundary = pick_point(agg, "boundary") or pick_point(agg, "near_boundary")
    exterior = pick_point(agg, "exterior")
    pairs: list[tuple[tuple[float, float], tuple[float, float], str]] = []
    if not _same_point(exterior, center):
        pairs.append((exterior, center, "out_to_work"))
        pairs.append((center, exterior, "work_to_out"))
    if center is not None and boundary is not None and not _same_point(center, boundary):
        pairs.append((center, boundary, "work_to_work"))
    rest_targets = [p for p in (center, boundary) if p is not None]
    rest_jobs = [(a, b, s) for a, b in rest_targets for s in REST_SEEDS]
    rest = (
        incremental_jobs(rest_jobs, worker_from_rest, run_dir / "raw" / "transitions_from_rest.csv", n_jobs, ("i_flex_end", "i_ext_end", "noise_seed"), chunk=max(6, n_jobs))
        if rest_jobs
        else pd.DataFrame()
    )
    if len(rest):
        rest.to_csv(run_dir / "05_processed" / "transitions_from_rest.csv", index=False)
    pair_jobs = [(a[0], a[1], b[0], b[1], s, k) for a, b, k in pairs for s in PAIR_SEEDS]
    pair = (
        incremental_jobs(
            pair_jobs,
            worker_pair,
            run_dir / "raw" / "transitions_pairs.csv",
            n_jobs,
            ("i_flex_start", "i_ext_start", "i_flex_end", "i_ext_end", "noise_seed", "kind"),
            chunk=max(4, n_jobs),
        )
        if pair_jobs
        else pd.DataFrame()
    )
    if len(pair):
        pair.to_csv(run_dir / "05_processed" / "transitions_pairs.csv", index=False)
    for start, end, kind in pairs:
        _save_example(run_dir, kind, start, end, PRE_MS)
    if center is not None:
        _save_example(run_dir, "from_rest", (0.0, 0.0), center, FROM_REST_PRE_MS)
    by_type = {}
    if len(pair):
        for k, g in pair.groupby("transition_type"):
            by_type[str(k)] = _summ(g, str(k))
    by_rest = {}
    if len(rest):
        for (fx, ex), g in rest.groupby(["i_flex_end", "i_ext_end"]):
            by_rest[f"{fx}_{ex}"] = _summ(g, f"from_rest_{fx}_{ex}")
    stats = {
        "selected_points_pA": {
            "center_or_interior": center,
            "boundary": boundary,
            "exterior": exterior,
        },
        "identical_current_pairs": 0,
        "event_key": "muscle_working",
        "windows_start_after_switch": True,
        "from_rest_by_target": by_rest,
        "pairs": by_type,
        "note": "Conditional probabilities use only realizations whose pre-switch muscle state was established for three windows. Currents are the map points, not a collapsed diagonal.",
    }
    write_json(run_dir / "06_statistics" / "04_transitions.json", stats)
    return stats
