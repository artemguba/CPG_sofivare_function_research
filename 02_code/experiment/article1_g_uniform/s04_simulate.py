"""Run missing G5, L, and (20,20) jobs. Resume-safe."""
from __future__ import annotations

import pandas as pd

from experiment.article1_g_final.jobs import job_static
from experiment.article1_g_uniform.common import DT_MS, JOB_KEYS, n_jobs_req
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log, incremental_jobs

JOB_COLS = ["stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "duration_ms",
            "run_s", "save_tr", "noise_mode", "sf", "se"]


def _jobs(path) -> list[tuple]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    df = pd.read_csv(path)
    if df.empty:
        return []
    df["run_s"] = str(current_run())
    out = []
    for r in df.itertuples(index=False):
        out.append((str(r.stage), float(r.i_flex), float(r.i_ext), int(r.noise_seed),
                    float(r.dt_ms), float(r.duration_ms), str(r.run_s), int(r.save_tr),
                    str(r.noise_mode), float(r.sf), float(r.se)))
    return out


def run_csv(name: str, src_jobs: str, out_csv: str, n_jobs: int | None) -> int:
    run = current_run()
    jobs = _jobs(run / "raw" / src_jobs)
    append_log(run, f"s04: {name} jobs={len(jobs)}")
    print(f"s04 {name}: {len(jobs)} jobs", flush=True)
    if not jobs:
        return 0
    nj = n_jobs_req(DT_MS, n_jobs)
    incremental_jobs(jobs, job_static, run / "raw" / out_csv, nj, JOB_KEYS,
                     key_pos=(0, 1, 2, 3, 4, 8), chunk=24)
    return len(jobs)


def g5(n_jobs: int | None = None) -> int:
    return run_csv("g5", "g5_jobs.csv", "g5_runs.csv", n_jobs)


def local(n_jobs: int | None = None) -> int:
    n1 = run_csv("local", "local_jobs.csv", "local_runs.csv", n_jobs)
    n2 = run_csv("pt2020", "pt2020_jobs.csv", "pt2020_runs.csv", n_jobs)
    return n1 + n2


def extra(n_jobs: int | None = None) -> int:
    return run_csv("extra100", "extra100_jobs.csv", "extra100_runs.csv", n_jobs)


def dt_jobs(n_jobs: int | None = None) -> int:
    from experiment.article1_g_uniform.common import DT_FINE_MS
    run = current_run()
    p = run / "raw" / "dt_jobs.csv"
    if not p.exists():
        return 0
    jobs = _jobs(p)
    if not jobs:
        return 0
    dt = float(jobs[0][4])
    nj = n_jobs_req(dt, n_jobs)
    append_log(run, f"s04: dt jobs={len(jobs)} dt={dt} n_jobs={nj}")
    incremental_jobs(jobs, job_static, run / "raw" / "dt_runs.csv", nj, JOB_KEYS,
                     key_pos=(0, 1, 2, 3, 4, 8), chunk=12 if dt <= DT_FINE_MS + 1e-12 else 24)
    return len(jobs)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=("g5", "local", "extra", "dt"), default="g5")
    p.add_argument("--n-jobs", type=int, default=12)
    args = p.parse_args()
    {"g5": g5, "local": local, "extra": extra, "dt": dt_jobs}[args.which](args.n_jobs)
