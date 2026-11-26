"""TZ §7: three entry strategies vs direct step on paired seeds near the muscle boundary."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import (
    N_JOBS_DEFAULT,
    PRACTICAL,
    append_log,
    holm,
    incremental_jobs,
    mcnemar_exact,
    md_table,
    paired_bootstrap_ci,
    production_dt,
    wilson_ci,
    write_json,
)
from experiment.article1_muscle.model import Segment
from experiment.article1_muscle.protocols import run_switch
from experiment.article1_muscle.s00_setup import current_run
from experiment.article1_muscle.selection import derive
from experiment.article1_muscle.survival import km_rmst

T_FINAL = 30_000.0
T_END = 60_000.0
N_SEEDS = 60
SEED0 = 55000
STRATS = ("control_step", "S1_prepulse", "S2_ramp", "S3_reset")
PREPULSE_PA, PREPULSE_MS = 3.0, 2_000.0
RAMP_MS = 20_000.0
RESET_MS = 5_000.0


def schedule(strategy: str, a: tuple[float, float], b: tuple[float, float]) -> tuple[list[Segment], dict]:
    af, ae = a
    bf, be = b
    if strategy == "control_step":
        segs = [Segment(0, T_FINAL, af, af, ae, ae)]
    elif strategy == "S1_prepulse":
        t0 = T_FINAL - PREPULSE_MS
        segs = [Segment(0, t0, af, af, ae, ae), Segment(t0, T_FINAL, bf + PREPULSE_PA, bf + PREPULSE_PA, be + PREPULSE_PA, be + PREPULSE_PA)]
    elif strategy == "S2_ramp":
        t0 = T_FINAL - RAMP_MS
        segs = [Segment(0, t0, af, af, ae, ae), Segment(t0, T_FINAL, af, bf, ae, be)]
    elif strategy == "S3_reset":
        t0 = T_FINAL - RESET_MS
        segs = [Segment(0, t0, af, af, ae, ae), Segment(t0, T_FINAL, 0, 0, 0, 0)]
    else:
        raise ValueError(strategy)
    segs.append(Segment(T_FINAL, T_END, bf, bf, be, be))
    extra = absdev = 0.0
    for s in segs:
        if s.t1 <= T_FINAL:
            dur = (s.t1 - s.t0) / 1000.0
            dev = 0.5 * ((s.if0 + s.if1) / 2 - af + (s.ie0 + s.ie1) / 2 - ae)
            extra += dur * dev
            absdev += dur * abs(dev)
    return segs, {"extra_charge_vs_holding_start_pA_s": extra, "abs_deviation_from_start_pA_s": absdev, "n_current_changes": len(segs) - 1}


def job(target: str, strategy: str, af: float, ae: float, bf: float, be: float, seed: int, dt: float) -> dict:
    segs, cost = schedule(strategy, (af, ae), (bf, be))
    r = run_switch(segs, T_END, seed, dt, None, T_FINAL)
    success = int(r["established"] == 1 and r["end_working"] == 1 and r["relapse"] == 0)
    return {"target": target, "strategy": strategy, "i_flex_start": af, "i_ext_start": ae, "i_flex_end": bf, "i_ext_end": be, "dt_ms": dt, **cost, **r, "success_primary": success}


def analyse(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, comp = [], []
    for tgt, g in df.groupby("target", sort=False):
        ctrl = g[g["strategy"] == "control_step"].set_index("noise_seed")
        for st, gs in g.groupby("strategy", sort=False):
            k, n = int(gs["success_primary"].sum()), len(gs)
            lo, hi = wilson_ci(k, n)
            est = gs[gs["established"] == 1]
            kc = int(est["success_primary"].sum())
            km = km_rmst(gs["t_stable_ms"].to_numpy(float), T_END - T_FINAL)
            rows.append({"target": tgt, "strategy": st, "n": n, "k_success": k, "p_success": k / n, "ci_low": lo, "ci_high": hi, "n_established": len(est),
                         "p_conditional_hold_given_established": (kc / len(est)) if len(est) else np.nan, "n_relapse": int(gs["relapse"].sum()),
                         "p_end_window_working": float(gs["end_working"].mean()), "mean_frac_working_windows": float(gs["frac_working"].mean()),
                         "n_censored_stable": int(gs["t_stable_ms"].isna().sum()), "median_t_stable_s": km["median_ms"] / 1000.0, "rmst_t_stable_s": km["rmst_ms"] / 1000.0,
                         "rmst_ci_low_s": km["rmst_ci"][0] / 1000.0, "rmst_ci_high_s": km["rmst_ci"][1] / 1000.0, "extra_charge_pA_s": gs["extra_charge_vs_holding_start_pA_s"].iloc[0],
                         "n_current_changes": int(gs["n_current_changes"].iloc[0])})
        ps = []
        for st in STRATS[1:]:
            s = g[g["strategy"] == st].set_index("noise_seed")
            idx = s.index.intersection(ctrl.index)
            a, b = s.loc[idx, "success_primary"].to_numpy(int), ctrl.loc[idx, "success_primary"].to_numpy(int)
            mc = mcnemar_exact(a, b)
            d, lo, hi = paired_bootstrap_ci((a - b).astype(float))
            ts = s.loc[idx, "t_stable_ms"].fillna(T_END - T_FINAL + 1).to_numpy() - ctrl.loc[idx, "t_stable_ms"].fillna(T_END - T_FINAL + 1).to_numpy()
            dt_m, dt_lo, dt_hi = paired_bootstrap_ci(ts / 1000.0)
            fw, fw_lo, fw_hi = paired_bootstrap_ci((s.loc[idx, "frac_working"] - ctrl.loc[idx, "frac_working"]).to_numpy(float))
            ew = mcnemar_exact(s.loc[idx, "end_working"].to_numpy(int), ctrl.loc[idx, "end_working"].to_numpy(int))
            ed, ed_lo, ed_hi = paired_bootstrap_ci((s.loc[idx, "end_working"] - ctrl.loc[idx, "end_working"]).to_numpy(float))
            comp.append({"target": tgt, "strategy": st, "n_pairs": len(idx), "p_strategy": a.mean(), "p_control": b.mean(), "diff": d, "diff_ci_low": lo, "diff_ci_high": hi,
                         "n10_strategy_only": mc["n10"], "n01_control_only": mc["n01"], "p_mcnemar_exact": mc["p"],
                         "paired_dt_stable_s_censored_as_horizon": dt_m, "dt_ci_low": dt_lo, "dt_ci_high": dt_hi,
                         "sec_diff_end_window_working": ed, "sec_end_ci_low": ed_lo, "sec_end_ci_high": ed_hi, "sec_p_mcnemar_end": ew["p"],
                         "sec_diff_frac_working": fw, "sec_frac_ci_low": fw_lo, "sec_frac_ci_high": fw_hi})
            ps.append(mc["p"])
        adj = holm(ps)
        for i, p in enumerate(adj):
            comp[-len(adj) + i]["p_holm"] = p
    c = pd.DataFrame(comp)
    b = PRACTICAL["strategy_p"]
    c["advantage_confirmed"] = (c["p_holm"] < 0.05) & (c["diff_ci_low"] > 0) & (c["diff"] >= b)
    c["harm_confirmed"] = (c["p_holm"] < 0.05) & (c["diff_ci_high"] < 0)
    c["practically_equivalent"] = (c["diff_ci_low"] > -b) & (c["diff_ci_high"] < b)
    return pd.DataFrame(rows), c


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    dt = production_dt(run)
    pp = derive(run)
    targets = []
    for t in pp["strategy_targets"]:
        bf, be = t["i_flex"], t["i_ext"]
        targets.append((f"{t['role']}({bf:g},{be:g})", max(bf - 2.0, 0.0), max(be - 2.0, 0.0), bf, be))
    jobs = [(name, st, af, ae, bf, be, SEED0 + s, dt) for name, af, ae, bf, be in targets for st in STRATS for s in range(N_SEEDS)]
    append_log(run, f"s07: strategies {len(jobs)} runs; targets={targets}")
    df = incremental_jobs(jobs, job, run / "raw" / "strategy_runs.csv", n_jobs, ("target", "strategy", "noise_seed", "dt_ms"), chunk=240, key_pos=(0, 1, 6, 7))
    s, c = analyse(df)
    s.to_csv(run / "06_statistics" / "strategies_summary.csv", index=False)
    c.to_csv(run / "06_statistics" / "strategies_vs_control.csv", index=False)
    any_adv = bool(c["advantage_confirmed"].any())
    verdict = {"any_advantage_confirmed": any_adv, "advantages": c.loc[c["advantage_confirmed"], ["target", "strategy", "diff", "p_holm"]].to_dict(orient="records"),
               "harms": c.loc[c["harm_confirmed"], ["target", "strategy", "diff", "p_holm"]].to_dict(orient="records"),
               "statement": "преимущество стратегии над прямым скачком подтверждено" if any_adv else "преимущество стратегий над прямым скачком не подтверждено"}
    write_json(run / "06_statistics" / "strategies_verdict.json", verdict)
    text = ["# Стратегии входа в мышечный режим против прямого скачка\n",
            f"Старт = цель − 2 пА; все методы достигают конечного тока в t = {T_FINAL/1000:g} с; запись {T_END/1000:g} с; {N_SEEDS} парных seed; dt = {dt} мс. "
            "Первичный исход: устойчивое установление (≥ 3 с) после t_final, сохраняющееся до конца (рабочее последнее окно, без рецидива). "
            "S1 — предимпульс +3 пА 2 с; S2 — линейная рампа 20 с; S3 — сброс 0 пА 5 с.\n",
            md_table(s, ".3g"), "\n## Парные сравнения (точный McNemar, Холм по 3 сравнениям внутри цели)\n", md_table(c, ".3g"), f"\n**Вывод:** {verdict['statement']}."]
    (run / "06_statistics" / "strategies_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    append_log(run, f"s07: {verdict['statement']}\n" + c[["target", "strategy", "p_strategy", "p_control", "diff", "diff_ci_low", "diff_ci_high", "p_holm"]].to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
