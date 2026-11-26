"""dt 0.025 / 0.0125 / 0.00625 before any 0–200 maps."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_ext.analysis import aggregate
from experiment.article1_map200.common import (
    COMPARE_POINTS,
    CONV_POINTS,
    DT_CONV,
    DT_MS,
    GEXT_RUN,
    N_CONV,
    PRACTICAL_DT,
    REPRO_STOP,
    SEED0,
    STATIC_MS,
    append_log,
    incremental_jobs,
    log_deviation,
    n_jobs_for_dt,
    write_json,
)
from experiment.article1_map200.jobs import job
from experiment.article1_map200.s00_setup import current_run


def _paired(df: pd.DataFrame, dt_a: float, dt_b: float) -> pd.DataFrame:
    rows = []
    for (i_f, i_e), g in df.groupby(["i_flex", "i_ext"]):
        aa = g[np.isclose(g["dt_ms"], dt_a)].set_index("noise_seed")
        bb = g[np.isclose(g["dt_ms"], dt_b)].set_index("noise_seed")
        idx = aa.index.intersection(bb.index)
        if not len(idx):
            continue
        def med(col):
            xa, xb = aa.loc[idx, col], bb.loc[idx, col]
            if xa.notna().any() and xb.notna().any():
                return float(xb.median() - xa.median())
            return float("nan")
        dP = float(bb.loc[idx, "muscle_working"].mean() - aa.loc[idx, "muscle_working"].mean())
        nfail = int(((aa.loc[idx, "numeric_ok"] == 0) | (bb.loc[idx, "numeric_ok"] == 0)).sum())
        row = {
            "i_flex": i_f, "i_ext": i_e, "dt_ref": dt_a, "dt": dt_b, "n": int(len(idx)),
            "n_numeric_fail": nfail, "dP": dP, "dFreq": med("freq_hz"), "dPLV": med("plv"),
            "dPhase": med("phase_error_deg"), "dAmp": med("amp_flex"),
            "p_ref": float(aa.loc[idx, "muscle_working"].mean()),
            "p": float(bb.loc[idx, "muscle_working"].mean()),
        }
        row["pass"] = bool(
            abs(row["dP"]) < PRACTICAL_DT["p"]
            and (not np.isfinite(row["dFreq"]) or abs(row["dFreq"]) < PRACTICAL_DT["freq_hz"] or nfail == len(idx))
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    jobs = []
    for dt in DT_CONV:
        for a, b in CONV_POINTS:
            for k in range(N_CONV):
                jobs.append(("conv", a, b, SEED0["conv"] + k, dt, STATIC_MS, str(run), int(dt == DT_MS)))
    # fine dt uses fewer workers; run per-dt to cap RAM
    parts = []
    for dt in DT_CONV:
        nj = n_jobs_for_dt(dt, n_jobs)
        sub = [j for j in jobs if j[4] == dt]
        append_log(run, f"s02: dt={dt} jobs={len(sub)} n_jobs={nj}")
        parts.append(incremental_jobs(
            sub, job, run / "raw" / f"conv_dt{dt}_runs.csv", nj,
            ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(0, 1, 2, 3, 4), chunk=24 if dt <= 0.007 else 36,
        ))
    df = pd.concat(parts, ignore_index=True, sort=False)
    df.to_csv(run / "raw" / "conv_runs.csv", index=False)
    cmp = pd.concat([_paired(df, 0.0125, 0.025), _paired(df, 0.00625, 0.0125)], ignore_index=True)
    cmp.to_csv(run / "04_numerics" / "dt_convergence.csv", index=False)
    all_pass = bool(len(cmp) and cmp["pass"].all())
    write_json(run / "04_numerics" / "dt_convergence.json", {
        "all_pass": all_pass,
        "n_fail": int((~cmp["pass"]).sum()) if len(cmp) else None,
        "failed_points": cmp.loc[~cmp["pass"], ["i_flex", "i_ext", "dt_ref", "dt", "dP", "dFreq"]].to_dict("records") if len(cmp) else [],
    })
    if not all_pass:
        log_deviation(run, "Сходимость dt нарушена на части точек; карты 0–200 при dt=0.025, затронутые высокие токи помечать. См. 04_numerics/dt_convergence.csv")

    # comparability vs G-ext confirm60 (same seeds 81000+)
    old_p = GEXT_RUN / "raw" / "confirm60_runs.csv"
    if old_p.exists():
        old = pd.read_csv(old_p, low_memory=False)
        jobs_c = [("compare", a, b, SEED0["compare"] + k, DT_MS, STATIC_MS, str(run), 0)
                  for a, b in COMPARE_POINTS for k in range(N_CONV)]
        new = incremental_jobs(
            jobs_c, job, run / "raw" / "compare_gext_runs.csv", n_jobs_for_dt(DT_MS, n_jobs),
            ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(0, 1, 2, 3, 4), chunk=36,
        )
        recs = []
        n_fail = 0
        for a, b in COMPARE_POINTS:
            o = old[(np.isclose(old["i_flex"], a)) & (np.isclose(old["i_ext"], b))]
            n = new[(np.isclose(new["i_flex"], a)) & (np.isclose(new["i_ext"], b))]
            for seed in range(SEED0["compare"], SEED0["compare"] + N_CONV):
                oo, nn = o[o["noise_seed"] == seed], n[n["noise_seed"] == seed]
                if oo.empty or nn.empty:
                    recs.append({"i_flex": a, "i_ext": b, "noise_seed": seed, "pass": False, "reason": "missing"})
                    n_fail += 1
                    continue
                r0, r1 = oo.iloc[0], nn.iloc[0]
                ok, reason = True, ""
                if int(r0.get("muscle_working", 0)) != int(r1.get("muscle_working", 0)):
                    ok, reason = False, "working"
                else:
                    for col, thr in REPRO_STOP.items():
                        x, y = r0.get(col), r1.get(col)
                        if pd.notna(x) and pd.notna(y) and abs(float(x) - float(y)) > thr:
                            ok, reason = False, col
                            break
                recs.append({"i_flex": a, "i_ext": b, "noise_seed": seed, "pass": ok, "reason": reason})
                n_fail += int(not ok)
        pd.DataFrame(recs).to_csv(run / "03_tests" / "comparability_gext.csv", index=False)
        reuse = n_fail == 0
        write_json(run / "03_tests" / "comparability_gext.json", {"n_fail": n_fail, "reuse_archive_confirm60": reuse})
        if not reuse:
            log_deviation(run, "Сопоставимость с 443 confirm60 не прошла; архивные пары не переносятся.")
        append_log(run, f"s02: comparability fail={n_fail} reuse={reuse}")
    agg = aggregate(df)
    agg.to_csv(run / "05_processed" / "conv_map.csv", index=False)
    append_log(run, f"s02: convergence all_pass={all_pass} n={len(df)}")


if __name__ == "__main__":
    main()
