"""05: Hysteresis vs sweep rate inside 0–20 pA (no 90 pA excursion)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr

from experiment.article1_additional.common import (
    I_MAX,
    N_JOBS_DEFAULT,
    PRIMARY_M,
    assert_in_domain,
    incremental_jobs,
    resolve_run_dir,
    write_json,
)
from experiment.ml_metrics import predict_ml_mode_fast
from experiment.v7.sim_api import run_step_levels

STAIR_LEVELS = [0.0, 4.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
HOLD_MS_LIST = [2000.0, 4000.0, 6000.0, 8000.0]
HYST_SEEDS = list(range(7300, 7315))


def _plateaus(hold_ms: float) -> list[tuple[float, float, float]]:
    """Return (t0, t1, I) for up then down, peak not repeated."""
    seq = STAIR_LEVELS + STAIR_LEVELS[-2::-1]
    out = []
    t = 0.0
    for i_val in seq:
        out.append((t, t + hold_ms, float(i_val)))
        t += hold_ms
    return out


def worker_stair(hold_ms: float, seed: int) -> list[dict]:
    plats = _plateaus(hold_ms)
    if any(p[2] < 0 or p[2] > I_MAX for p in plats):
        raise ValueError("staircase left 0–20 pA")
    levels = [(t0, i) for t0, _t1, i in plats]
    duration = plats[-1][1]
    res = run_step_levels(levels, seed=int(seed), duration_ms=duration)
    t = np.asarray(res["t_ms"], dtype=float)
    ff = np.asarray(res["F_flex"], dtype=float)
    fe = np.asarray(res["F_ext"], dtype=float)
    rows = []
    seen = {}
    for t0, t1, i_val in plats:
        assert_in_domain(i_val, i_val)
        direction = "up" if i_val not in seen else "down"
        seen[i_val] = seen.get(i_val, 0) + 1
        win = 2000.0
        a = max(t0, t1 - win)
        mask = (t >= a) & (t < t1)
        if np.count_nonzero(mask) < 50:
            m_val = float("nan")
        else:
            try:
                m = predict_ml_mode_fast(t[mask], ff[mask], fe[mask], threshold=PRIMARY_M)
                m_val = float(m["plv"])
            except Exception:
                m_val = float("nan")
        rows.append(
            {
                "hold_ms": float(hold_ms),
                "seed": int(seed),
                "i_stim": float(i_val),
                "direction": direction,
                "t0_ms": float(t0),
                "t1_ms": float(t1),
                "M": m_val,
                "visit": int(seen[i_val]),
            }
        )
    return rows


def _worker_flat(hold_ms: float, seed: int) -> dict:
    """Flatten list-of-rows worker for incremental CSV (one row per call is easier).

    We instead write a special path: one job returns a list; incremental_jobs
    expects dicts. Use a wrapper that stores a JSON-like flattened first row
    marker? Better: expand in a custom runner below.
    """
    raise NotImplementedError


def run_stairs(path: Path, n_jobs: int) -> pd.DataFrame:
    from joblib import Parallel, delayed

    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(float(h), int(s)) for h in HOLD_MS_LIST for s in HYST_SEEDS]
    done: set[tuple] = set()
    if path.exists() and path.stat().st_size > 0:
        prev = pd.read_csv(path)
        if not prev.empty:
            done = {
                (round(float(h), 4), int(s))
                for h, s in prev[["hold_ms", "seed"]].drop_duplicates().itertuples(index=False)
            }
    remaining = [j for j in jobs if (round(j[0], 4), j[1]) not in done]
    chunk = 8
    for i in range(0, len(remaining), chunk):
        batch = remaining[i : i + chunk]
        lists = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(worker_stair)(h, s) for h, s in batch
        )
        new_df = pd.DataFrame([row for block in lists for row in block])
        if path.exists() and path.stat().st_size > 0:
            new_df = pd.concat([pd.read_csv(path), new_df], ignore_index=True)
        new_df.to_csv(path, index=False)
        print(f"wrote {path.name}: {len(new_df)} rows", flush=True)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def main(run_dir: Path | None = None, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    run_dir = run_dir or resolve_run_dir()
    model = os.environ.get("CPG_HISTGB_MODEL", "")
    if "corrected_dynamic_2s" not in model:
        raise RuntimeError("Sweep-rate experiment requires corrected dynamic 2 s model")
    raw = run_stairs(run_dir / "raw" / "hysteresis_staircase.csv", n_jobs)
    raw.to_csv(run_dir / "processed" / "hysteresis_staircase.csv", index=False)

    loops = []
    for (hold, seed), g in raw.groupby(["hold_ms", "seed"]):
        up = g[g["direction"] == "up"].set_index("i_stim")["M"]
        down = g[g["direction"] == "down"].set_index("i_stim")["M"]
        common = sorted(set(up.index).intersection(down.index) - {0.0, 20.0})
        for i_val in common:
            loops.append(
                {
                    "hold_ms": float(hold),
                    "seed": int(seed),
                    "i_stim": float(i_val),
                    "M_up": float(up.loc[i_val]),
                    "M_down": float(down.loc[i_val]),
                    "delta_M": float(down.loc[i_val] - up.loc[i_val]),
                    "abs_delta_M": float(abs(down.loc[i_val] - up.loc[i_val])),
                }
            )
    loop_df = pd.DataFrame(loops)
    loop_df.to_csv(run_dir / "processed" / "hysteresis_deltaM.csv", index=False)

    by_hold_i = (
        loop_df.groupby(["hold_ms", "i_stim"])
        .agg(
            n=("delta_M", "size"),
            delta_M_mean=("delta_M", "mean"),
            delta_M_std=("delta_M", "std"),
            abs_delta_mean=("abs_delta_M", "mean"),
            M_up_mean=("M_up", "mean"),
            M_down_mean=("M_down", "mean"),
        )
        .reset_index()
    )
    by_hold_i.to_csv(run_dir / "processed" / "hysteresis_deltaM_summary.csv", index=False)

    seed_width = (
        loop_df.groupby(["hold_ms", "seed"])["abs_delta_M"].mean().reset_index(name="mean_abs_delta")
    )
    width_by_hold = (
        seed_width.groupby("hold_ms")["mean_abs_delta"].agg(["mean", "std", "count"]).reset_index()
    )
    rho, p_rho = spearmanr(seed_width["hold_ms"], seed_width["mean_abs_delta"])

    friedman = None
    wide = seed_width.pivot(index="seed", columns="hold_ms", values="mean_abs_delta")
    if wide.shape[1] == len(HOLD_MS_LIST) and wide.dropna().shape[0] >= 5:
        cols = [wide[h].dropna() for h in HOLD_MS_LIST]
        common_n = min(len(c) for c in cols)
        if common_n >= 5:
            aligned = [wide[h].loc[wide.dropna().index] for h in HOLD_MS_LIST]
            stat, p_fr = friedmanchisquare(*aligned)
            friedman = {"stat": float(stat), "p": float(p_fr), "n_seeds": int(len(aligned[0]))}

    payload = {
        "model": model,
        "domain": "0-20 pA staircase, no 90 pA",
        "levels": STAIR_LEVELS,
        "hold_ms": HOLD_MS_LIST,
        "n_seeds": len(HYST_SEEDS),
        "n_rows": int(len(raw)),
        "mean_abs_delta_by_hold": width_by_hold.to_dict(orient="records"),
        "spearman_abs_delta_vs_hold": {"rho": float(rho), "p": float(p_rho)},
        "friedman_hold_effect": friedman,
        "note": "delta_M = M_down - M_up at the same I. Rate dependence is tested, not assumed.",
    }
    write_json(run_dir / "stats" / "05_hysteresis_sweep_rate.json", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None, args.n_jobs))
