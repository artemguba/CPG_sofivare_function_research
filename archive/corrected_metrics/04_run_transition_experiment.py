"""04: Dynamic reachability map inside 0–20 pA (no 90 pA)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_additional.common import (
    I_MAX,
    I_MIN,
    M_DYN_STEP_MS,
    M_DYN_WINDOW_MS,
    N_JOBS_DEFAULT,
    PRIMARY_M,
    SUCCESS_HOLD_MS,
    assert_in_domain,
    incremental_jobs,
    resolve_run_dir,
    t_settle_ms,
    write_json,
)
from experiment.v7.metrics_transient import sliding_m_dyn
from experiment.v7.sim_api import run_step_levels

FROM_REST_TARGETS = [6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
PAIR_LEVELS = [8.0, 12.0, 14.0, 16.0, 19.0]
FROM_REST_SEEDS = list(range(7100, 7115))
PAIR_SEEDS = list(range(7200, 7212))
FROM_REST_MS = 12_000.0
PRE_MS = 6_000.0
POST_MS = 10_000.0


def _sliding(res: dict) -> dict:
    return sliding_m_dyn(
        res["t_ms"],
        res["F_flex"],
        res["F_ext"],
        window_ms=M_DYN_WINDOW_MS,
        step_ms=M_DYN_STEP_MS,
        threshold=PRIMARY_M,
    )


def worker_from_rest(i_target: float, seed: int) -> dict:
    assert_in_domain(i_target, i_target)
    levels = [(0.0, float(i_target))]
    res = run_step_levels(levels, seed=int(seed), duration_ms=FROM_REST_MS)
    sl = _sliding(res)
    t_set, cens = t_settle_ms(sl["t_center_ms"], sl["M_dyn"], t_switch=0.0, t_end=FROM_REST_MS)
    m_tail = sl["M_dyn"][sl["t_center_ms"] >= FROM_REST_MS - 1500.0]
    return {
        "protocol": "from_rest",
        "i_start": 0.0,
        "i_end": float(i_target),
        "seed": int(seed),
        "T_settle_ms": float(t_set),
        "censored": int(cens),
        "success": int(1 - cens),
        "M_tail_mean": float(np.nanmean(m_tail)) if m_tail.size else float("nan"),
        "M_max": float(np.nanmax(sl["M_dyn"])) if sl["M_dyn"].size else float("nan"),
        "duration_ms": FROM_REST_MS,
    }


def worker_pair(i_start: float, i_end: float, seed: int) -> dict:
    assert_in_domain(i_start, i_start)
    assert_in_domain(i_end, i_end)
    total = PRE_MS + POST_MS
    levels = [
        (0.0, float(i_start)),
        (PRE_MS, float(i_end)),
    ]
    res = run_step_levels(levels, seed=int(seed), duration_ms=total)
    sl = _sliding(res)
    half_window = M_DYN_WINDOW_MS / 2.0
    pre = sl["M_dyn"][
        (sl["t_center_ms"] >= PRE_MS - M_DYN_WINDOW_MS)
        & (sl["t_center_ms"] <= PRE_MS - half_window)
    ]
    pre_ok = int(pre.size > 0 and float(np.nanmean(pre)) >= PRIMARY_M)
    valid_from = PRE_MS + half_window
    t_after_valid, cens = t_settle_ms(
        sl["t_center_ms"],
        sl["M_dyn"],
        t_switch=valid_from,
        t_end=total,
    )
    t_set = (
        float(t_after_valid + half_window)
        if not cens
        else float(total - PRE_MS)
    )
    post = sl["M_dyn"][sl["t_center_ms"] >= total - 1500.0]
    return {
        "protocol": "pair_switch",
        "i_start": float(i_start),
        "i_end": float(i_end),
        "seed": int(seed),
        "precondition_pass": pre_ok,
        "T_settle_ms": float(t_set),
        "censored": int(cens),
        "success": int(1 - cens),
        "M_pre_mean": float(np.nanmean(pre)) if pre.size else float("nan"),
        "M_post_mean": float(np.nanmean(post)) if post.size else float("nan"),
        "M_max": float(np.nanmax(sl["M_dyn"])) if sl["M_dyn"].size else float("nan"),
        "duration_ms": total,
    }


def _summarize(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(keys):
        if not isinstance(key, tuple):
            key = (key,)
        rec = {k: v for k, v in zip(keys, key)}
        rec["n"] = int(len(g))
        rec["success_rate"] = float(g["success"].mean())
        rec["censor_rate"] = float(g["censored"].mean())
        ok = g[g["censored"] == 0]["T_settle_ms"]
        rec["T_settle_mean_uncensored"] = float(ok.mean()) if len(ok) else float("nan")
        rec["T_settle_median_uncensored"] = float(ok.median()) if len(ok) else float("nan")
        rec["M_end_mean"] = float(g.get("M_tail_mean", g.get("M_post_mean")).mean())
        if "precondition_pass" in g.columns:
            rec["precondition_pass_rate"] = float(g["precondition_pass"].mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    model = os.environ.get("CPG_HISTGB_MODEL", "")
    if "corrected_dynamic_2s" not in model:
        raise RuntimeError("Reachability requires corrected dynamic 2 s model")
    if any(x < I_MIN or x > I_MAX for x in FROM_REST_TARGETS + PAIR_LEVELS):
        raise ValueError("reachability currents must stay in 0–20 pA")

    rest_jobs = [(float(i), int(s)) for i in FROM_REST_TARGETS for s in FROM_REST_SEEDS]
    rest = incremental_jobs(
        rest_jobs,
        worker_from_rest,
        run_dir / "raw" / "reachability_from_rest.csv",
        n_jobs=n_jobs,
        key_cols=("i_end", "seed"),
        chunk=15,
    )
    pair_jobs = [
        (float(a), float(b), int(s))
        for a in PAIR_LEVELS
        for b in PAIR_LEVELS
        if a != b
        for s in PAIR_SEEDS
    ]
    pairs = incremental_jobs(
        pair_jobs,
        worker_pair,
        run_dir / "raw" / "reachability_pairs.csv",
        n_jobs=n_jobs,
        key_cols=("i_start", "i_end", "seed"),
        chunk=12,
    )
    rest_sum = _summarize(rest, ["i_end"]) if len(rest) else pd.DataFrame()
    pair_sum = _summarize(pairs, ["i_start", "i_end"]) if len(pairs) else pd.DataFrame()
    rest.to_csv(run_dir / "processed" / "reachability_from_rest.csv", index=False)
    pairs.to_csv(run_dir / "processed" / "reachability_pairs.csv", index=False)
    rest_sum.to_csv(run_dir / "processed" / "reachability_from_rest_summary.csv", index=False)
    pair_sum.to_csv(run_dir / "processed" / "reachability_pairs_summary.csv", index=False)

    payload = {
        "model": model,
        "domain": "0-20 pA only",
        "from_rest_n": int(len(rest)),
        "from_rest_success_rate": float(rest["success"].mean()) if len(rest) else float("nan"),
        "pair_n": int(len(pairs)),
        "pair_success_rate": float(pairs["success"].mean()) if len(pairs) else float("nan"),
        "pair_success_given_precondition": float(
            pairs.loc[pairs["precondition_pass"] == 1, "success"].mean()
        )
        if len(pairs) and "precondition_pass" in pairs.columns
        else float("nan"),
        "window_ms": M_DYN_WINDOW_MS,
        "step_ms": M_DYN_STEP_MS,
        "success_hold_ms": SUCCESS_HOLD_MS,
        "note": "T_settle is censored, never imputed. Success = uncensored reach of M>=0.70 for 500 ms.",
    }
    write_json(run_dir / "stats" / "04_reachability.json", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
