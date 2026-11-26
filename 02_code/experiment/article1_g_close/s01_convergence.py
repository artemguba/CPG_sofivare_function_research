"""Choose one production dt from paired 0.025 / 0.0125 / 0.00625 checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_close.common import (
    CONV_POINTS,
    CONV_REQUIRED,
    DT_MS_CAND,
    N_CONV,
    PRACTICAL,
    SEED_CONV0,
    STATIC_MS,
    append_log,
    incremental_jobs,
    log_deviation,
    n_jobs_for_dt,
    write_json,
)
from experiment.article1_g_close.jobs import job
from experiment.article1_g_close.s00_setup import current_run

KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms")


def _pair(df: pd.DataFrame, dt_a: float, dt_b: float) -> pd.DataFrame:
    rows = []
    for (i_f, i_e), g in df.groupby(["i_flex", "i_ext"]):
        aa = g[np.isclose(g["dt_ms"], dt_a)].set_index("noise_seed")
        bb = g[np.isclose(g["dt_ms"], dt_b)].set_index("noise_seed")
        idx = aa.index.intersection(bb.index)
        if not len(idx):
            continue
        dP = float(bb.loc[idx, "muscle_working"].mean() - aa.loc[idx, "muscle_working"].mean())
        fa, fb = aa.loc[idx, "freq_hz"], bb.loc[idx, "freq_hz"]
        dF = float(fb.median() - fa.median()) if fa.notna().any() and fb.notna().any() else float("nan")
        both_quiet = (not fa.notna().any()) and (not fb.notna().any())
        ok = abs(dP) < PRACTICAL["p"] and (both_quiet or (not np.isfinite(dF)) or abs(dF) < PRACTICAL["freq_hz"])
        rows.append({"i_flex": i_f, "i_ext": i_e, "dt_ref": dt_a, "dt": dt_b, "n": int(len(idx)), "dP": dP, "dFreq": dF, "pass": ok})
    return pd.DataFrame(rows)


def _all_required_pass(cmp: pd.DataFrame, dt_a, dt_b) -> bool:
    g = cmp[np.isclose(cmp["dt_ref"], dt_a) & np.isclose(cmp["dt"], dt_b)]
    for a, b in CONV_REQUIRED:
        r = g[np.isclose(g["i_flex"], a) & np.isclose(g["i_ext"], b)]
        if r.empty or not bool(r["pass"].iloc[0]):
            return False
    return True


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    parts = []
    for dt in DT_MS_CAND:
        nj = n_jobs_for_dt(dt, n_jobs)
        jobs = [("conv", a, b, SEED_CONV0 + k, dt, STATIC_MS, str(run), int(dt == 0.0125))
                for a, b in CONV_POINTS for k in range(N_CONV)]
        append_log(run, f"s01: dt={dt} jobs={len(jobs)} n_jobs={nj}")
        parts.append(incremental_jobs(
            jobs, job, run / "raw" / f"conv_dt{dt}.csv", nj, KEYS, key_pos=(0, 1, 2, 3, 4),
            chunk=24 if dt <= 0.007 else 36,
        ))
    df = pd.concat(parts, ignore_index=True, sort=False)
    df.to_csv(run / "raw" / "conv_runs.csv", index=False)
    cmp = pd.concat([_pair(df, 0.0125, 0.025), _pair(df, 0.00625, 0.0125)], ignore_index=True)
    cmp.to_csv(run / "04_numerics" / "dt_convergence.csv", index=False)
    use_025 = _all_required_pass(cmp, 0.0125, 0.025)
    ok_0125 = _all_required_pass(cmp, 0.00625, 0.0125)
    if use_025:
        chosen, limited = 0.025, False
        reason = "все обязательные точки проходят 0.025 vs 0.0125"
    else:
        chosen, limited = 0.0125, (not ok_0125)
        reason = "0.025 не проходит; рабочий шаг 0.0125" + ("; 0.0125 vs 0.00625 тоже нарушен — выводы ограничены" if limited else "")
        log_deviation(run, reason)
    bounds = [(a, b) for a, b in CONV_POINTS if (a, b) not in CONV_REQUIRED]
    bound_fail = []
    g025 = cmp[np.isclose(cmp["dt_ref"], 0.0125) & np.isclose(cmp["dt"], 0.025)]
    for a, b in bounds:
        r = g025[np.isclose(g025["i_flex"], a) & np.isclose(g025["i_ext"], b)]
        if r.empty or not bool(r["pass"].iloc[0]):
            bound_fail.append({"i_flex": a, "i_ext": b, "pass": False if r.empty else bool(r["pass"].iloc[0]),
                               "dP": None if r.empty else float(r["dP"].iloc[0]),
                               "dFreq": None if r.empty else float(r["dFreq"].iloc[0])})
    if bound_fail:
        log_deviation(run, "граница (36,36)/(40,40) не проходит 0.025 vs 0.0125; подтверждающая сетка на выбранном dt, границу map200 не подтверждаем")
    write_json(run / "06_statistics" / "dt_choice.json", {
        "chosen_dt_ms": chosen, "limited": limited, "reason": reason,
        "use_025": use_025, "ok_0125_vs_00625": ok_0125,
        "required_pass_025": use_025, "bound_fail_025_vs_0125": bound_fail,
        "note": "подтверждающие точки только на chosen_dt; (36,36) dt-чувствительна, не входит в сетку 33 точек",
    })
    (run / "04_numerics" / "dt_choice.md").write_text(f"# dt\n\nchosen={chosen} limited={limited}\n\n{reason}\n", encoding="utf-8")
    append_log(run, f"s01: chosen_dt={chosen} limited={limited}")


if __name__ == "__main__":
    main()
