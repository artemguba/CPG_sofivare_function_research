"""TZ §6: paired up/down sweeps through the diagonal muscle boundary; same-direction and washout controls; ramps."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import (
    N_JOBS_DEFAULT,
    PRACTICAL,
    WIN_MS,
    append_log,
    incremental_jobs,
    md_table,
    paired_bootstrap_ci,
    production_dt,
    write_json,
)
from experiment.article1_muscle.metrics import segment_windows, static_score
from experiment.article1_muscle.model import Segment, simulate
from experiment.article1_muscle.s00_setup import current_run

LEVELS = np.round(np.arange(4.0, 9.0 + 1e-9, 0.25), 2)
HOLDS_MS = (5_000.0, 15_000.0)
RAMPS = (0.05, 0.2)
WASHOUT_MS = 10_000.0
N_SEEDS = 40
SEED0 = 54000
METRICS = ("freq_hz", "amp_flex", "plv", "phase_error_deg", "coactivation")
LOOP_AREA_MIN = 0.25


def staircase(levels: np.ndarray, hold: float, t0: float = 0.0) -> tuple[list[Segment], list[tuple[float, float, float]]]:
    segs, marks = [], []
    t = t0
    for lv in levels:
        segs.append(Segment(t, t + hold, lv, lv, lv, lv))
        marks.append((t, t + hold, float(lv)))
        t += hold
    return segs, marks


def score_levels(r: dict, marks, hold: float, branch: str) -> list[dict]:
    rows = []
    sc_ms = min(5_000.0, hold)
    for i, (a, b, lv) in enumerate(marks):
        s = static_score(r, score_ms=sc_ms, t_end_ms=b)
        rows.append({"branch": branch, "level_index": i, "I_pA": lv, "muscle_working": int(s["muscle_working"]), **{k: s[k] for k in METRICS}})
    return rows


def job_stair(protocol: str, hold: float, seed: int, dt: float) -> list[dict]:
    up, down = LEVELS, LEVELS[::-1][1:]
    if protocol == "up_down":
        s1, m1 = staircase(up, hold)
        s2, m2 = staircase(down, hold, s1[-1].t1)
        segs, branches = s1 + s2, [("up", m1), ("down", m2)]
    elif protocol == "up_washout_up":
        s1, m1 = staircase(up, hold)
        t = s1[-1].t1
        wash = Segment(t, t + WASHOUT_MS, 0.0, 0.0, 0.0, 0.0)
        s2, m2 = staircase(up, hold, t + WASHOUT_MS)
        segs, branches = s1 + [wash] + s2, [("up", m1), ("up_repeat", m2)]
    elif protocol == "down_washout_down":
        s0 = [Segment(0.0, 10_000.0, LEVELS[-1], LEVELS[-1], LEVELS[-1], LEVELS[-1])]
        s1, m1 = staircase(LEVELS[::-1], hold, 10_000.0)
        t = s1[-1].t1
        s_hi = Segment(t, t + WASHOUT_MS, LEVELS[-1], LEVELS[-1], LEVELS[-1], LEVELS[-1])
        s2, m2 = staircase(LEVELS[::-1], hold, t + WASHOUT_MS)
        segs, branches = s0 + s1 + [s_hi] + s2, [("down", m1), ("down_repeat", m2)]
    else:
        raise ValueError(protocol)
    dur = segs[-1].t1
    r = simulate(segs, dur, seed, dt_ms=dt, scheme="fixed")
    rows = []
    for name, marks in branches:
        rows += score_levels(r, marks, hold, name)
    return [{"protocol": protocol, "hold_ms": hold, "noise_seed": seed, "dt_ms": dt, **x} for x in rows]


def job_ramp(rate: float, seed: int, dt: float) -> list[dict]:
    lo, hi = float(LEVELS[0]), float(LEVELS[-1])
    t_pre = 10_000.0
    t_ramp = (hi - lo) / rate * 1000.0
    segs = [Segment(0.0, t_pre, lo, lo, lo, lo), Segment(t_pre, t_pre + t_ramp, lo, hi, lo, hi), Segment(t_pre + t_ramp, t_pre + 2 * t_ramp, hi, lo, hi, lo)]
    dur = t_pre + 2 * t_ramp
    r = simulate(segs, dur, seed, dt_ms=dt, scheme="fixed")
    rows = []
    for branch, a, b, i0, i1 in (("up", t_pre, t_pre + t_ramp, lo, hi), ("down", t_pre + t_ramp, dur, hi, lo)):
        for w in segment_windows(r, a, b):
            tc = 0.5 * (w["t_start_ms"] + w["t_end_ms"])
            cur = i0 + (i1 - i0) * (tc - a) / (b - a)
            rows.append({"protocol": f"ramp_{rate:g}", "rate_pA_s": rate, "noise_seed": seed, "dt_ms": dt, "branch": branch, "I_center_pA": cur, "muscle_working": int(w["muscle_working"]),
                         **{k: w[k] for k in METRICS}})
    return rows


def _run_lists(jobs, fn, path, n_jobs, keys):
    from joblib import Parallel, delayed

    if path.exists():
        return pd.read_csv(path, low_memory=False)
    res = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(fn)(*j) for j in jobs)
    df = pd.DataFrame([row for rows in res for row in rows])
    df.to_csv(path, index=False)
    return df


def switch_currents(g: pd.DataFrame, branch: str) -> float:
    """Lowest working level of a branch: ON for an up branch (first sustained 1), OFF for a down branch (last 1 before sustained 0)."""
    b = g[g["branch"] == branch].sort_values("level_index")
    x, lv = b["muscle_working"].to_numpy(int), b["I_pA"].to_numpy(float)
    if branch.startswith("up"):
        for i in range(len(x) - 1):
            if x[i] == 1 and x[i + 1] == 1:
                return float(lv[i])
        return np.nan
    for i in range(len(x) - 1):
        if x[i] == 0 and x[i + 1] == 0:
            return float(lv[i - 1]) if i > 0 and x[i - 1] == 1 else np.nan
    return float(lv[-1]) if x[-1] == 1 else np.nan


def loop_area(g: pd.DataFrame, b1: str, b2: str) -> float:
    a = g[g["branch"] == b1].groupby("I_pA")["muscle_working"].mean()
    b = g[g["branch"] == b2].groupby("I_pA")["muscle_working"].mean()
    idx = a.index.intersection(b.index)
    return float(np.trapezoid((b.loc[idx] - a.loc[idx]).to_numpy(), idx.to_numpy()))


def analyse_stair(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sw_rows, lvl_rows, verdict = [], [], {}
    for (prot, hold), g in df.groupby(["protocol", "hold_ms"]):
        b1, b2 = {"up_down": ("up", "down"), "up_washout_up": ("up", "up_repeat"), "down_washout_down": ("down", "down_repeat")}[prot]
        per = []
        for seed, gs in g.groupby("noise_seed"):
            per.append({"protocol": prot, "hold_ms": hold, "noise_seed": seed, "I_switch_" + b1: switch_currents(gs, b1), "I_switch_" + b2: switch_currents(gs, b2),
                        "loop_area_seed": loop_area(gs, b1, b2)})
        per = pd.DataFrame(per)
        shift = per["I_switch_" + b1] - per["I_switch_" + b2]
        m, lo, hi = paired_bootstrap_ci(shift.to_numpy())
        seeds = per["noise_seed"].unique()
        rng = np.random.default_rng(21)
        areas = []
        for _ in range(2000):
            pick = rng.choice(seeds, seeds.size)
            gg = pd.concat([g[g["noise_seed"] == s].assign(noise_seed=k) for k, s in enumerate(pick)])
            areas.append(loop_area(gg, b1, b2))
        area = loop_area(g, b1, b2)
        sw_rows.append({"protocol": prot, "hold_ms": hold, "branches": f"{b1} − {b2}", "n_seeds": len(per), "n_valid_shift": int(shift.notna().sum()),
                        "mean_I_switch_" + b1: per["I_switch_" + b1].mean(), "mean_I_switch_" + b2: per["I_switch_" + b2].mean(),
                        "shift_mean_pA": m, "shift_ci_low": lo, "shift_ci_high": hi, "loop_area_pA": area, "loop_area_ci_low": float(np.percentile(areas, 2.5)),
                        "loop_area_ci_high": float(np.percentile(areas, 97.5))})
        for lv, gl in g.groupby("I_pA"):
            a = gl[gl["branch"] == b1].set_index("noise_seed")
            b = gl[gl["branch"] == b2].set_index("noise_seed")
            idx = a.index.intersection(b.index)
            row = {"protocol": prot, "hold_ms": hold, "I_pA": lv, "n_pairs": len(idx), "P_" + b1: a.loc[idx, "muscle_working"].mean(), "P_" + b2: b.loc[idx, "muscle_working"].mean()}
            d, l, h = paired_bootstrap_ci((b.loc[idx, "muscle_working"] - a.loc[idx, "muscle_working"]).to_numpy(float))
            row.update({"dP": d, "dP_ci_low": l, "dP_ci_high": h})
            for k in METRICS:
                d, l, h = paired_bootstrap_ci((b.loc[idx, k] - a.loc[idx, k]).to_numpy(float))
                row.update({f"d_{k}": d, f"d_{k}_ci_low": l, f"d_{k}_ci_high": h})
            lvl_rows.append(row)
    sw = pd.DataFrame(sw_rows)
    lv = pd.DataFrame(lvl_rows)
    b = PRACTICAL["switch_current_pA"]
    main = sw[sw["protocol"] == "up_down"]
    ctrl = sw[sw["protocol"] != "up_down"]
    confirmed = bool(len(main) == len(HOLDS_MS) and (main["shift_ci_low"] > b).all() and not (ctrl["shift_ci_low"] > b).any())
    equivalent = bool(len(main) and ((main["shift_ci_low"] > -b) & (main["shift_ci_high"] < b)).all())
    verdict = {"practical_bound_pA": b, "loop_area_min_pA": LOOP_AREA_MIN, "hysteresis_confirmed": confirmed, "equivalence_within_bound": equivalent,
               "statement": ("гистерезис мышечного выхода подтверждён" if confirmed else "гистерезис мышечного выхода в исследованных условиях не выявлен")
               + ("; сдвиг тока переключения практически эквивалентен нулю (95% ДИ внутри ±0,5 пА)" if equivalent and not confirmed else "")}
    return sw, lv, verdict


def analyse_ramps(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    bins = np.round(np.arange(4.0, 9.0 + 1e-9, 0.25), 2)
    df = df.assign(I_bin=np.round(np.round(df["I_center_pA"] * 4) / 4, 2))
    for (prot, b), g in df.groupby(["protocol", "I_bin"]):
        u = g[g["branch"] == "up"].groupby("noise_seed")["muscle_working"].mean()
        d = g[g["branch"] == "down"].groupby("noise_seed")["muscle_working"].mean()
        idx = u.index.intersection(d.index)
        m, lo, hi = paired_bootstrap_ci((d.loc[idx] - u.loc[idx]).to_numpy(float))
        rows.append({"protocol": prot, "I_pA": b, "n_pairs": len(idx), "P_up": u.loc[idx].mean(), "P_down": d.loc[idx].mean(), "dP": m, "dP_ci_low": lo, "dP_ci_high": hi})
    out = pd.DataFrame(rows)
    areas = []
    for prot, g in df.groupby("protocol"):
        per = g.groupby(["noise_seed", "branch", "I_bin"])["muscle_working"].mean().unstack("branch").dropna()
        per = (per["down"] - per["up"]).rename("d").reset_index()
        seed_area = per.groupby("noise_seed").apply(lambda x: float(np.trapezoid(x.sort_values("I_bin")["d"].to_numpy(), x.sort_values("I_bin")["I_bin"].to_numpy())), include_groups=False)
        m, lo, hi = paired_bootstrap_ci(seed_area.to_numpy())
        lag = g.groupby(["noise_seed", "branch"]).apply(lambda x: x.loc[x["muscle_working"] == 1, "I_center_pA"].min(), include_groups=False).unstack("branch")
        dm, dlo, dhi = paired_bootstrap_ci((lag["up"] - lag["down"]).to_numpy(float))
        areas.append({"protocol": prot, "n_seeds": int(seed_area.size), "loop_area_pA": m, "loop_area_ci_low": lo, "loop_area_ci_high": hi,
                      "shift_lowest_working_up_minus_down_pA": dm, "shift_ci_low": dlo, "shift_ci_high": dhi})
    return out, pd.DataFrame(areas)


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    dt = production_dt(run)
    seeds = [SEED0 + s for s in range(N_SEEDS)]
    jobs = [(p, h, s, dt) for p in ("up_down", "up_washout_up", "down_washout_down") for h in HOLDS_MS for s in seeds]
    append_log(run, f"s06: hysteresis staircase {len(jobs)} runs; levels {LEVELS[0]}–{LEVELS[-1]} step 0.25; holds {HOLDS_MS}")
    st = _run_lists(jobs, job_stair, run / "raw" / "hysteresis_staircase_levels.csv", n_jobs, None)
    jr = [(rate, s, dt) for rate in RAMPS for s in seeds]
    append_log(run, f"s06: ramps {len(jr)} runs")
    rp = _run_lists(jr, job_ramp, run / "raw" / "hysteresis_ramp_windows.csv", n_jobs, None)
    sw, lv, verdict = analyse_stair(st)
    rr, ra = analyse_ramps(rp)
    sw.to_csv(run / "06_statistics" / "hysteresis_switch_currents.csv", index=False)
    lv.to_csv(run / "06_statistics" / "hysteresis_levels_paired.csv", index=False)
    rr.to_csv(run / "06_statistics" / "hysteresis_ramps.csv", index=False)
    ra.to_csv(run / "06_statistics" / "hysteresis_ramp_loop_area.csv", index=False)
    write_json(run / "06_statistics" / "hysteresis_verdict.json", {**verdict, "switch": sw.to_dict(orient="records"), "ramp_loop_area": ra.to_dict(orient="records")})
    text = ["# Гистерезис мышечного выхода на диагональной границе\n",
            f"Лестница {LEVELS[0]}→{LEVELS[-1]}→{LEVELS[0]} пА, шаг 0,25 пА, выдержка 5 и 15 с; уровень оценивается по последним min(5 с, H) выдержки. {N_SEEDS} парных seed (одна реализация проходит обе ветви). "
            f"Контроли: повторный проход вверх после washout 10 с при 0 пА; повторный проход вниз после 10 с при {LEVELS[-1]} пА. Ramp 0,05 и 0,2 пА/с (окна 2 с, ток в центре окна). dt = {dt} мс.\n",
            "Ток переключения на seed: наименьший рабочий уровень ветви (вверх — первый уровень с двумя рабочими подряд; вниз — последний рабочий уровень перед двумя нерабочими подряд). Сдвиг = ветвь1 − ветвь2.\n",
            md_table(sw, ".3g"), "\n## Вердикт\n", f"- {verdict['statement']}", f"- Практическая граница сдвига: ±{PRACTICAL['switch_current_pA']} пА; граница площади петли P(I): {LOOP_AREA_MIN} пА.",
            "- Большое p-значение не трактуется как эквивалентность; эквивалентность заявляется только если 95% ДИ целиком внутри границы.",
            "\n## Площадь петли для ramp\n", md_table(ra, ".3g"),
            "\n## Уровни (up_down), парные разности down − up\n", md_table(lv[lv["protocol"] == "up_down"][["hold_ms", "I_pA", "n_pairs", "P_up", "P_down", "dP", "dP_ci_low", "dP_ci_high", "d_freq_hz", "d_plv", "d_phase_error_deg"]], ".3g")]
    (run / "06_statistics" / "hysteresis_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    append_log(run, f"s06: {verdict['statement']}\n" + sw[["protocol", "hold_ms", "shift_mean_pA", "shift_ci_low", "shift_ci_high", "loop_area_pA", "loop_area_ci_low", "loop_area_ci_high"]].to_string() + "\n" + ra.to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
