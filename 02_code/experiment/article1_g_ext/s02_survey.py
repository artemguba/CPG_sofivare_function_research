"""TZ §2 survey grid 0–40 step 4. Reuse 36 interior archive nodes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_ext.analysis import aggregate
from experiment.article1_g_ext.common import (
    DT_MS,
    MUSCLE_RUN,
    N_JOBS_DEFAULT,
    N_SURVEY,
    SEED0,
    STATIC_MS,
    SURVEY_MAX,
    SURVEY_STEP,
    append_log,
    incremental_jobs,
    jd_from_currents,
    md_table,
    write_json,
)
from experiment.article1_g_ext.jobs import job
from experiment.article1_g_ext.s00_setup import current_run
from experiment.article1_g_ext.scoring import pattern_class


def survey_nodes() -> list[tuple[float, float]]:
    v = np.round(np.arange(0.0, SURVEY_MAX + 1e-9, SURVEY_STEP), 6)
    return [(float(a), float(b)) for a in v for b in v]


def archive_rows() -> pd.DataFrame:
    old = pd.read_csv(MUSCLE_RUN / "raw" / "map_runs.csv")
    old = old[old["grid"] == "main"] if "grid" in old.columns else old
    keep = []
    for i_f, i_e in survey_nodes():
        if i_f <= 20.0 + 1e-9 and i_e <= 20.0 + 1e-9:
            g = old[(np.isclose(old["i_flex"], i_f)) & (np.isclose(old["i_ext"], i_e))].copy()
            if g.empty:
                continue
            g = g[g["noise_seed"].between(SEED0["archive"], SEED0["archive"] + N_SURVEY - 1)]
            keep.append(g)
    if not keep:
        return pd.DataFrame()
    df = pd.concat(keep, ignore_index=True)
    jdi = [jd_from_currents(a, b) for a, b in zip(df["i_flex"], df["i_ext"])]
    df["J"] = [x[0] for x in jdi]
    df["dI"] = [x[1] for x in jdi]
    df["stage"] = "archive"
    df["source"] = "archive"
    df["numeric_ok"] = 1
    df["phase_valid"] = df["plv"].notna().astype(int)
    df["freq_outside_band"] = ((df["freq_flex_hz"] < 1.0) | (df["freq_flex_hz"] > 10.0) | (df["freq_ext_hz"] < 1.0) | (df["freq_ext_hz"] > 10.0)).fillna(False).astype(int)
    df["pattern_class"] = [pattern_class({**r, "numeric_ok": 1, "phase_valid": int(pd.notna(r.get("plv")))}) for r in df.to_dict(orient="records")]
    df["code"] = "oct5_map_runs"
    df["trace"] = ""
    return df


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    nodes = survey_nodes()
    old_n = [(a, b) for a, b in nodes if a <= 20.0 + 1e-9 and b <= 20.0 + 1e-9]
    new_n = [(a, b) for a, b in nodes if not (a <= 20.0 + 1e-9 and b <= 20.0 + 1e-9)]
    arch = archive_rows()
    arch.to_csv(run / "raw" / "survey_archive.csv", index=False)
    jobs = [("survey12", a, b, SEED0["survey"] + k, DT_MS, STATIC_MS, str(run), 1) for a, b in new_n for k in range(N_SURVEY)]
    write_json(run / "06_statistics" / "survey_plan.json", {"n_old": len(old_n), "n_new": len(new_n), "n_jobs": len(jobs)})
    new = incremental_jobs(jobs, job, run / "raw" / "survey12_runs.csv", n_jobs, ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms"), key_pos=(0, 1, 2, 3, 4), chunk=72)
    parts = [p for p in (arch, new) if p is not None and len(p)]
    df = pd.concat(parts, ignore_index=True, sort=False)
    df.to_csv(run / "raw" / "survey_all.csv", index=False)
    agg = aggregate(df)
    agg.to_csv(run / "05_processed" / "survey_map.csv", index=False)
    (run / "06_statistics" / "survey_map.md").write_text("# Обзор 0–40 шаг 4\n\n36 узлов из архива 5 октября; 85 новых по 12 seed.\n\n" + md_table(agg.head(40), ".3g") + "\n", encoding="utf-8")
    p40 = float(agg.loc[np.isclose(agg["i_flex"], 40) & np.isclose(agg["i_ext"], 40), "p_working"].iloc[0]) if ((np.isclose(agg["i_flex"], 40) & np.isclose(agg["i_ext"], 40)).any()) else np.nan
    if "i_applied_flex" in new.columns:
        g40 = new[(np.isclose(new["i_flex"], 40.0)) & (np.isclose(new["i_ext"], 40.0))]
        if len(g40):
            med = float(g40["i_applied_flex"].median())
            if abs(med - 40.0) > 2.0:
                raise RuntimeError(
                    f"applied I_flex at (40,40) median={med}; driver still clips to the 0–20 protocol bound"
                )
    a20 = agg[(np.isclose(agg["i_flex"], 20.0)) & (np.isclose(agg["i_ext"], 20.0))]
    a40 = agg[(np.isclose(agg["i_flex"], 40.0)) & (np.isclose(agg["i_ext"], 40.0))]
    if len(a20) and len(a40):
        f20, f40 = float(a20["freq_median_active"].iloc[0]), float(a40["freq_median_active"].iloc[0])
        p20v, p40v = float(a20["plv_median_valid"].iloc[0]), float(a40["plv_median_valid"].iloc[0])
        if np.isfinite(f20) and np.isfinite(f40) and abs(f20 - f40) < 1e-6 and np.isfinite(p20v) and np.isfinite(p40v) and abs(p20v - p40v) < 1e-9:
            raise RuntimeError("(20,20) and (40,40) metrics identical: currents above 20 are not being applied")
    append_log(run, f"s02: survey old={len(old_n)} new={len(new_n)} rows={len(df)} P(40,40)={p40}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
