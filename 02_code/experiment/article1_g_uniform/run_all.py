"""TZ 20.10.2026 uniform G5 map. Resume with --from-step."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiment.article1_g_uniform import (
    s00_setup, s01_lock, s02_design, s03_credit, s04_simulate, s05_manifest,
    s06_extra, s07_metrics, s08_dt, s09_figures, s10_verify, s11_report, s12_pack, s13_rebuild,
)
from experiment.article1_g_uniform.s00_setup import set_current_run
from experiment.article1_muscle.common import append_log


def main() -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=12)
    p.add_argument("--from-step", type=int, default=0)
    p.add_argument("--stop-after", type=int, default=99)
    args = p.parse_args()
    if args.run_dir:
        run = Path(args.run_dir)
        set_current_run(run)
        os.environ["ARTICLE1_RUN"] = str(run)
    else:
        run = s00_setup.main()
    os.environ["ARTICLE1_RUN"] = str(run)
    os.environ["ARTICLE1_N_JOBS"] = str(args.n_jobs)

    if args.from_step <= 1 <= args.stop_after:
        s01_lock.main()
    if args.from_step <= 2 <= args.stop_after:
        s02_design.main()
    if args.from_step <= 3 <= args.stop_after:
        s03_credit.main()
    if args.from_step <= 4 <= args.stop_after:
        append_log(run, "run_all: G5 missing nodes")
        s04_simulate.g5(args.n_jobs)
    if args.from_step <= 5 <= args.stop_after:
        append_log(run, "run_all: L and (20,20)")
        s04_simulate.local(args.n_jobs)
    if args.from_step <= 6 <= args.stop_after:
        append_log(run, "run_all: metrics after G5+L")
        s07_metrics.main()
    if args.from_step <= 7 <= args.stop_after:
        append_log(run, "run_all: extra n=100 after complete G5 survey")
        s06_extra.main()
        s04_simulate.extra(args.n_jobs)
        s07_metrics.main()
    if args.from_step <= 8 <= args.stop_after:
        append_log(run, "run_all: dt=0.00625")
        s08_dt.main()
        s04_simulate.dt_jobs(args.n_jobs)
        s08_dt.run_compare()
    if args.from_step <= 9 <= args.stop_after:
        s09_figures.main()
    if args.from_step <= 10 <= args.stop_after:
        s05_manifest.main()
        s13_rebuild.main()
        s11_report.main()
        s10_verify.main()
    if args.from_step <= 11 <= args.stop_after:
        s12_pack.main()
        s10_verify.main()
    append_log(run, f"run_all stopped after requested steps; run={run}")
    print(run)
    return run


if __name__ == "__main__":
    main()
