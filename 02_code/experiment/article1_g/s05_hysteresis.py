"""TZ G §3: s-staircase hysteresis; long holds only if 15 s difference persists."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiment.article1_g.common import (
    I_IN,
    N_JOBS_DEFAULT,
    PRACTICAL_S,
    REC_TRACE_MS,
    S_COARSE,
    SEED0,
    append_log,
    incremental_jobs,
    md_table,
    norm_key,
    paired_bootstrap_ci,
    write_json,
)
from experiment.article1_g.model import simulate_g
from experiment.article1_g.phase import score_with_1to1
from experiment.article1_g.s00_setup import current_run
from experiment.article1_muscle.common import PRACTICAL
from experiment.article1_muscle.model import Segment

LEVELS = list(S_COARSE)
HOLDS = (5_000.0, 15_000.0)
WASHOUT_MS = 10_000.0
N_SEEDS = 40
BRANCH_PAIRS = {
    "up_down": ("up", "down"),
    "up_washout_up": ("up", "up_repeat"),
    "down_washout_down": ("down", "down_repeat"),
}


def staircase_s(levels, hold: float, t0: float = 0.0):
    marks = []
    s_levels = []
    t = t0
    for lv in levels:
        s_levels.append((t, float(lv)))
        marks.append((t, t + hold, float(lv)))
        t += hold
    return s_levels, marks, t


def job_stair(protocol: str, hold: float, seed: int, i_f: float, i_e: float, dt: float) -> list[dict]:
    if protocol == "up_down":
        s1, m1, t = staircase_s(LEVELS, hold)
        s2, m2, t = staircase_s(list(reversed(LEVELS))[1:], hold, t)
        s_all, branches = s1 + s2, (("up", m1), ("down", m2))
    elif protocol == "up_washout_up":
        s1, m1, t = staircase_s(LEVELS, hold)
        s_all = s1 + [(t, 0.0)]
        t = t + WASHOUT_MS
        s2, m2, t = staircase_s(LEVELS, hold, t)
        s_all = s_all + s2
        branches = (("up", m1), ("up_repeat", m2))
    elif protocol == "down_washout_down":
        s_all = [(0.0, float(LEVELS[-1]))]
        t = 10_000.0
        s1, m1, t = staircase_s(list(reversed(LEVELS)), hold, t)
        s_all = s_all + s1 + [(t, float(LEVELS[-1]))]
        t = t + WASHOUT_MS
        s2, m2, t = staircase_s(list(reversed(LEVELS)), hold, t)
        s_all = s_all + s2
        branches = (("down", m1), ("down_repeat", m2))
    else:
        raise ValueError(protocol)
    rec = simulate_g(
        [Segment(0.0, t, i_f, i_f, i_e, i_e)],
        t,
        seed,
        dt_ms=dt,
        rec_dt_ms=REC_TRACE_MS,
        s_levels=s_all,
    )
    rows = []
    sc_ms = min(5_000.0, hold)
    for branch, marks in branches:
        for idx, (t0, t1, s) in enumerate(marks):
            sc = score_with_1to1(rec, score_ms=sc_ms, t_end_ms=t1)
            rows.append({
                "protocol": protocol, "hold_ms": hold, "branch": branch, "level_index": idx,
                "s": s, "noise_seed": seed, "dt_ms": dt,
                "muscle_working": int(sc["muscle_working"]), "plv": sc["plv"],
                "phase_error_deg": sc["phase_error_deg"], "freq_hz": sc["freq_hz"],
                "active_both": sc["active_both"], "share_1to1": sc.get("share_1to1"),
                "phase_valid": sc.get("phase_valid"),
            })
    return rows


def job_long(hist: str, hold: float, s_star: float, seed: int, i_f: float, i_e: float, dt: float, s_hist: float) -> dict:
    t_hist, t_end = 10_000.0, 10_000.0 + hold
    rec = simulate_g(
        [Segment(0.0, t_end, i_f, i_f, i_e, i_e)],
        t_end,
        seed,
        dt_ms=dt,
        rec_dt_ms=REC_TRACE_MS,
        s_levels=((0.0, s_hist), (t_hist, s_star)),
    )
    sc = score_with_1to1(rec, score_ms=min(5_000.0, hold))
    return {
        "hist": hist, "hold_ms": hold, "s": s_star, "noise_seed": seed,
        "muscle_working": int(sc["muscle_working"]), "plv": sc["plv"],
        "phase_error_deg": sc["phase_error_deg"], "freq_hz": sc["freq_hz"],
    }


def run_list_jobs(jobs, fn, path: Path, n_jobs: int) -> pd.DataFrame:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple] = set()
    if path.exists() and path.stat().st_size > 0:
        prev = pd.read_csv(path, low_memory=False)
        if not prev.empty and {"protocol", "hold_ms", "noise_seed"}.issubset(prev.columns):
            done = {
                norm_key(r)
                for r in prev[["protocol", "hold_ms", "noise_seed"]].drop_duplicates().itertuples(index=False, name=None)
            }
    remaining = [j for j in jobs if norm_key((j[0], j[1], j[2])) not in done]
    chunk = 8
    for i in range(0, len(remaining), chunk):
        batch = remaining[i : i + chunk]
        res = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(fn)(*j) for j in batch)
        new_df = pd.DataFrame([row for rows in res for row in rows])
        header = not (path.exists() and path.stat().st_size > 0)
        new_df.to_csv(path, mode="a", header=header, index=False)
        print(f"{path.name}: +{len(batch)} ({i + len(batch)}/{len(remaining)})", flush=True)
    return pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame()


def switch_s(g: pd.DataFrame, branch: str) -> float:
    """First sustained working on an up sweep; last working before sustained off on a down sweep."""
    b = g[g["branch"] == branch].sort_values("level_index")
    if b.empty:
        return float("nan")
    x, lv = b["muscle_working"].to_numpy(int), b["s"].to_numpy(float)
    if branch.startswith("up"):
        for i in range(len(x) - 1):
            if x[i] == 1 and x[i + 1] == 1:
                return float(lv[i])
        return float("nan")
    for i in range(len(x) - 1):
        if x[i] == 0 and x[i + 1] == 0:
            return float(lv[i - 1]) if i > 0 and x[i - 1] == 1 else float("nan")
    return float(lv[-1]) if x[-1] == 1 else float("nan")


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    i_f, i_e = I_IN
    jobs = []
    for prot in ("up_down", "up_washout_up", "down_washout_down"):
        for hold in HOLDS:
            for k in range(N_SEEDS):
                jobs.append((prot, hold, SEED0["hyst"] + k, i_f, i_e, 0.025))
    df = run_list_jobs(jobs, job_stair, run / "raw" / "weight_hysteresis_levels.csv", n_jobs)

    sw_rows = []
    for (prot, hold), g in df.groupby(["protocol", "hold_ms"]):
        b1, b2 = BRANCH_PAIRS[prot]
        shifts = []
        for _, gs in g.groupby("noise_seed"):
            shifts.append(switch_s(gs, b1) - switch_s(gs, b2))
        d = np.asarray(shifts, dtype=float)
        d = d[np.isfinite(d)]
        m, lo, hi = paired_bootstrap_ci(d) if d.size else (np.nan, np.nan, np.nan)
        sw_rows.append({
            "protocol": prot, "hold_ms": hold, "branches": f"{b1}-{b2}",
            "n": int(d.size), "shift_mean": m, "shift_ci_low": lo, "shift_ci_high": hi,
        })
    sw = pd.DataFrame(sw_rows)
    sw.to_csv(run / "06_statistics" / "weight_hysteresis_shift.csv", index=False)

    lv_rows = []
    g15 = df[(df["protocol"] == "up_down") & (np.isclose(df["hold_ms"], 15_000.0))]
    for s, gs in g15.groupby("s"):
        u = gs[gs["branch"] == "up"].drop_duplicates("noise_seed").set_index("noise_seed")["muscle_working"]
        dwn = gs[gs["branch"] == "down"].drop_duplicates("noise_seed").set_index("noise_seed")["muscle_working"]
        idx = u.index.intersection(dwn.index)
        diff = (dwn.loc[idx] - u.loc[idx]).to_numpy(float)
        m, lo, hi = paired_bootstrap_ci(diff) if len(idx) else (np.nan, np.nan, np.nan)
        lv_rows.append({
            "s": float(s), "n_pairs": int(len(idx)),
            "P_up": float(u.loc[idx].mean()) if len(idx) else np.nan,
            "P_down": float(dwn.loc[idx].mean()) if len(idx) else np.nan,
            "dP": m, "dP_ci_low": lo, "dP_ci_high": hi,
        })
    lv = pd.DataFrame(lv_rows).sort_values("s") if lv_rows else pd.DataFrame()
    lv.to_csv(run / "06_statistics" / "weight_hysteresis_levels.csv", index=False)

    def row_at(protocol: str, hold: float):
        hit = sw[(sw["protocol"] == protocol) & (np.isclose(sw["hold_ms"], hold))]
        return hit.iloc[0] if len(hit) else None

    a15, a5 = row_at("up_down", 15_000.0), row_at("up_down", 5_000.0)
    w15 = row_at("up_washout_up", 15_000.0)
    confirmed = bool(
        a15 is not None and a5 is not None
        and a15["shift_ci_low"] > PRACTICAL_S
        and a5["shift_ci_low"] > PRACTICAL_S
        and not (w15 is not None and w15["shift_ci_low"] > PRACTICAL_S)
    )
    equivalent = bool(
        a15 is not None
        and np.isfinite(a15["shift_ci_low"])
        and a15["shift_ci_low"] >= -PRACTICAL_S
        and a15["shift_ci_high"] <= PRACTICAL_S
    )
    suspect = pd.DataFrame()
    if len(lv):
        suspect = lv[(lv["dP_ci_low"] > 0) | (lv["dP_ci_high"] < 0)]
        suspect = suspect[suspect["dP"].abs() >= PRACTICAL["p"]]
    long_note = "не требовалась"
    long_verdict = None
    if len(suspect) and not confirmed:
        s_star = float(suspect.loc[suspect["dP"].abs().idxmax(), "s"])
        long_note = f"подозрительный s={s_star}: выдержки 30 и 60 с из двух предысторий"
        long_jobs = []
        for hold in (30_000.0, 60_000.0):
            for hist, s_hist in (("from_low", 0.0), ("from_high", 2.5)):
                for k in range(N_SEEDS):
                    long_jobs.append((hist, hold, s_star, SEED0["hold"] + k, i_f, i_e, 0.025, s_hist))
        ldf = incremental_jobs(
            long_jobs, job_long, run / "raw" / "weight_longhold.csv", n_jobs,
            ("hist", "hold_ms", "s", "noise_seed"),
        )
        lrows = []
        for (hold, s), gs in ldf.groupby(["hold_ms", "s"]):
            lo = gs[gs["hist"] == "from_low"].set_index("noise_seed")["muscle_working"]
            hi = gs[gs["hist"] == "from_high"].set_index("noise_seed")["muscle_working"]
            idx = lo.index.intersection(hi.index)
            diff = (hi.loc[idx] - lo.loc[idx]).to_numpy(float)
            m, clo, chi = paired_bootstrap_ci(diff) if len(idx) else (np.nan, np.nan, np.nan)
            lrows.append({"hold_ms": hold, "s": s, "n_pairs": int(len(idx)), "dP": m, "dP_ci_low": clo, "dP_ci_high": chi})
        lsum = pd.DataFrame(lrows)
        lsum.to_csv(run / "06_statistics" / "weight_longhold.csv", index=False)
        transient = bool(len(lsum) and ((lsum["dP_ci_low"] >= -PRACTICAL["p"]) & (lsum["dP_ci_high"] <= PRACTICAL["p"])).all())
        long_verdict = "переходная память" if transient else "различие на 30–60 с не уложилось в ±0,10; устойчивый гистерезис всё равно не заявлен без критерия сдвига s"
        long_note += f"; {long_verdict}"
    if confirmed:
        statement = "устойчивый гистерезис по s подтверждён заранее заданным критерием сдвига (H = 5 и 15 с; контроль после выдержки такого сдвига не даёт)"
    elif equivalent:
        statement = "устойчивый гистерезис по s не выявлен; сдвиг s_switch практически эквивалентен нулю (95% ДИ внутри ±0,25)"
    else:
        statement = "устойчивый гистерезис по s не выявлен (критерий подтверждения не выполнен)"
    if long_verdict == "переходная память":
        statement = "различие на 15 с не удерживается при 30–60 с: переходная память, не доказанная бистабильность"
    verdict = {
        "hysteresis_confirmed": confirmed,
        "equivalence_within_bound": equivalent,
        "statement": statement,
        "long_hold": long_note,
        "shift": sw.to_dict(orient="records"),
        "strategies_launched": False,
        "strategies_reason": "новые способы преодоления гистерезиса не запускались: гистерезис по весам не подтверждён"
        if not confirmed else "гистерезис подтверждён; стратегии не входят в это ТЗ",
    }
    write_json(run / "06_statistics" / "weight_hysteresis_verdict.json", verdict)
    (run / "06_statistics" / "weight_hysteresis.md").write_text(
        "# Гистерезис по s (внутренняя токовая пара 17, 15)\n\n"
        + statement
        + "\n\n"
        + md_table(sw, ".3g")
        + "\n\n"
        + (md_table(lv, ".3g") if len(lv) else "")
        + f"\n\nДолгая выдержка: {long_note}\n",
        encoding="utf-8",
    )
    append_log(run, f"s05: {statement}; long={long_note}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
