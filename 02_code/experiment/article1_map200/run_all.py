"""Sequential 0–200 map. Caps workers by dt; does not overwrite prior packages."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_map200 import (
    s00_setup,
    s01_current,
    s02_convergence,
    s03_survey,
    s04_mid_refine,
    s05_figures,
    s06_report,
)
from experiment.article1_map200.common import N_JOBS_MAP, append_log


def main() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_MAP)
    parser.add_argument("--from-step", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=6)
    args = parser.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif args.from_step > 0:
        run_dir = s00_setup.current_run()
    else:
        run_dir = s00_setup.main()

    steps = [
        (0, "setup / freeze plan", lambda: None),
        (1, "current delivery 0/80/100/150/200", lambda: s01_current.main(args.n_jobs)),
        (2, "dt convergence then G-ext comparability", lambda: s02_convergence.main(args.n_jobs)),
        (3, "survey 0-200 step 10 + 400 off-grid", lambda: s03_survey.main(args.n_jobs)),
        (4, "0-80 step 5 / refine / confirm60", lambda: s04_mid_refine.main(args.n_jobs)),
        (5, "figures", lambda: s05_figures.main()),
        (6, "report / zip (no traces)", lambda: s06_report.main(run_dir)),
    ]
    append_log(run_dir, f"start map200 n_jobs={args.n_jobs} from={args.from_step} stop={args.stop_after}")
    for number, title, fn in steps:
        if number < args.from_step or number > args.stop_after:
            append_log(run_dir, f"skip {number} {title}")
            continue
        if number == 0:
            append_log(run_dir, f"done {number} {title} (run={run_dir.name})")
            continue
        append_log(run_dir, f"begin {number} {title}")
        fn()
        append_log(run_dir, f"done {number} {title}")
    append_log(run_dir, "all article1_map200 steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
