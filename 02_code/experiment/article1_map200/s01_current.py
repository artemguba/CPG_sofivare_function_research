"""TZ: currents 0, 80, 100, 150, 200 must actually enter the model."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_map200.common import (
    CHECK_I,
    DT_MS,
    I_APPLY_MAX,
    N_CONV,
    SEED0,
    STATIC_MS,
    append_log,
    incremental_jobs,
    n_jobs_for_dt,
    write_json,
)
from experiment.article1_map200.jobs import job
from experiment.article1_map200.s00_setup import current_run


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    nj = n_jobs_for_dt(DT_MS, n_jobs)
    pts = [(a, a) for a in CHECK_I] + [(a, 0.0) for a in CHECK_I if a > 0] + [(0.0, a) for a in CHECK_I if a > 0]
    jobs = [("current", a, b, SEED0["current"] + k, DT_MS, STATIC_MS, str(run), 1) for a, b in pts for k in range(N_CONV)]
    df = incremental_jobs(
        jobs, job, run / "raw" / "current_check_runs.csv", nj,
        ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(0, 1, 2, 3, 4), chunk=36,
    )
    rows = []
    fail = []
    for a, b in pts:
        g = df[(np.isclose(df["i_flex"], a)) & (np.isclose(df["i_ext"], b))]
        med_f = float(g["i_applied_flex"].median()) if len(g) else float("nan")
        med_e = float(g["i_applied_ext"].median()) if len(g) else float("nan")
        clip = int(((g["clipped_flex"] == 1) | (g["clipped_ext"] == 1)).any()) if len(g) else 1
        tol_f = max(3.0, 0.03 * max(abs(a), 1.0))
        tol_e = max(3.0, 0.03 * max(abs(b), 1.0))
        ok = bool(np.isfinite(med_f) and abs(med_f - a) <= tol_f and np.isfinite(med_e) and abs(med_e - b) <= tol_e)
        rows.append({"i_flex": a, "i_ext": b, "n": int(len(g)), "i_applied_flex": med_f, "i_applied_ext": med_e,
                     "any_clipped": clip, "pass": ok, "i_max_driver": I_APPLY_MAX})
        if a >= 100 and not ok:
            fail.append((a, b, med_f, med_e))
    tab = pd.DataFrame(rows)
    tab.to_csv(run / "04_numerics" / "current_delivery.csv", index=False)
    (run / "04_numerics" / "current_delivery.md").write_text(
        "# Подача тока\n\n" + tab.to_string(index=False) + f"\n\ni_max={I_APPLY_MAX}\n", encoding="utf-8"
    )
    write_json(run / "04_numerics" / "current_delivery.json", {"pass": bool(tab["pass"].all()), "fail": fail, "i_max": I_APPLY_MAX})
    g200 = tab[np.isclose(tab["i_flex"], 200) & np.isclose(tab["i_ext"], 200)]
    if len(g200) and float(g200["i_applied_flex"].iloc[0]) <= 85:
        raise RuntimeError("I=200 still clipped near 80; stop maps")
    if fail:
        raise RuntimeError(f"current delivery failed: {fail}")
    append_log(run, f"s01: current delivery pass={bool(tab['pass'].all())} i_max={I_APPLY_MAX} n_jobs={nj}")


if __name__ == "__main__":
    main()
