"""TZ §5: out→work and work→out transitions between map-derived points (muscle labels only)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import N_JOBS_DEFAULT, append_log, incremental_jobs, md_table, production_dt, wilson_ci, write_json
from experiment.article1_muscle.model import step_schedule
from experiment.article1_muscle.protocols import run_switch
from experiment.article1_muscle.s00_setup import current_run
from experiment.article1_muscle.selection import derive
from experiment.article1_muscle.survival import km_rmst

T_SWITCH = 20_000.0
T_END = 60_000.0
N_SEEDS = 40
SEED0 = 53000
HORIZON = 40_000.0


def job(pair: str, kind: str, a_f: float, a_e: float, b_f: float, b_e: float, seed: int, dt: float) -> dict:
    segs = step_schedule([(0.0, a_f, a_e), (T_SWITCH, b_f, b_e)], T_END)
    r = run_switch(segs, T_END, seed, dt, T_SWITCH, T_SWITCH)
    return {"pair": pair, "transition_type": kind, "i_flex_start": a_f, "i_ext_start": a_e, "i_flex_end": b_f, "i_ext_end": b_e, "dt_ms": dt, **r}


def pairs(pp: dict) -> list[tuple]:
    ex, c, i, b = pp["exterior"], pp["centre"], pp["interior"], pp["boundary"]
    out = []
    for tgt in (c, i, b):
        out.append((f"out_to_work:{ex['role']}->{tgt['role']}", "out_to_work", ex["i_flex"], ex["i_ext"], tgt["i_flex"], tgt["i_ext"]))
    for src in (c, i):
        for tgt in (ex, b):
            out.append((f"work_to_out:{src['role']}->{tgt['role']}", "work_to_out", src["i_flex"], src["i_ext"], tgt["i_flex"], tgt["i_ext"]))
    return [p for p in out if (p[2], p[3]) != (p[4], p[5])]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pair, g in df.groupby("pair", sort=False):
        kind = g["transition_type"].iloc[0]
        need = "out" if kind == "out_to_work" else "work"
        ok = g[g["initial_state"] == need]
        n = len(ok)
        row = {"pair": pair, "transition_type": kind, "start": f"({g['i_flex_start'].iloc[0]:g},{g['i_ext_start'].iloc[0]:g})", "end": f"({g['i_flex_end'].iloc[0]:g},{g['i_ext_end'].iloc[0]:g})",
               "n_runs": len(g), "n_confirmed_start": n, "n_excluded_unestablished": int((g["initial_state"] != need).sum())}
        for name, col in (("first_entry", "t_first_ms"), ("stable", "t_stable_ms"), ("stable_loss", "t_loss_ms"), ("first_off", "t_first_off_ms")):
            k = int(ok[col].notna().sum())
            lo, hi = wilson_ci(k, n)
            row.update({f"k_{name}": k, f"p_{name}": k / n if n else np.nan, f"p_{name}_ci_low": lo, f"p_{name}_ci_high": hi, f"n_censored_{name}": n - k})
            km = km_rmst(ok[col].to_numpy(float), HORIZON)
            row.update({f"median_t_{name}_s": km["median_ms"] / 1000.0, f"rmst_{name}_s": km["rmst_ms"] / 1000.0, f"rmst_{name}_ci_low_s": km["rmst_ci"][0] / 1000.0, f"rmst_{name}_ci_high_s": km["rmst_ci"][1] / 1000.0})
        ke = int((ok["end_working"] == 1).sum())
        lo, hi = wilson_ci(ke, n)
        row.update({"k_end_working": ke, "p_end_working": ke / n if n else np.nan, "p_end_ci_low": lo, "p_end_ci_high": hi,
                    "n_relapse": int(ok["relapse"].sum()), "n_established": int(ok["established"].sum())})
        rows.append(row)
    return pd.DataFrame(rows)


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    dt = production_dt(run)
    pp = derive(run)
    pl = pairs(pp)
    jobs = [(*p, SEED0 + s, dt) for p in pl for s in range(N_SEEDS)]
    append_log(run, f"s05: transitions {len(pl)} pairs × {N_SEEDS} seeds; points={ {k: (v['i_flex'], v['i_ext']) for k, v in pp.items() if isinstance(v, dict) and 'i_flex' in v} }")
    df = incremental_jobs(jobs, job, run / "raw" / "transition_runs.csv", n_jobs, ("pair", "noise_seed", "dt_ms"), chunk=120, key_pos=(0, 6, 7))
    s = summarize(df)
    s.to_csv(run / "06_statistics" / "transitions_summary.csv", index=False)
    cols = ["pair", "n_runs", "n_confirmed_start", "n_excluded_unestablished", "k_first_entry", "p_first_entry", "k_stable", "p_stable", "p_stable_ci_low", "p_stable_ci_high",
            "n_censored_stable", "median_t_stable_s", "rmst_stable_s", "k_stable_loss", "p_stable_loss", "p_stable_loss_ci_low", "p_stable_loss_ci_high", "median_t_stable_loss_s",
            "k_end_working", "p_end_working", "n_relapse"]
    text = ["# Переходы мышечного режима (только F_flex/F_ext)\n",
            f"Переключение в {T_SWITCH/1000:g} с, запись {T_END/1000:g} с, {N_SEEDS} seed на пару, dt = {dt} мс. Окна 2 с / 250 мс начинаются ≥ переключение + 400 мс. "
            "Условные доли — среди реализаций с подтверждённым исходным состоянием; неуспехи цензурируются на горизонте 40 с (KM/RMST).\n",
            md_table(s[cols], ".3g")]
    (run / "06_statistics" / "transitions_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    write_json(run / "06_statistics" / "transitions_pairs.json", {"pairs": [list(p) for p in pl], "points": pp})
    append_log(run, "s05: done\n" + s[["pair", "n_confirmed_start", "p_first_entry", "p_stable", "p_stable_loss", "p_end_working", "n_relapse"]].to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
