"""One-command muscle-only Article 1 pipeline. Original files are not overwritten."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_muscle import (
    s00_setup,
    s01_dt_diagnosis,
    s02_convergence,
    s03_synthetic_tests,
    s04_map,
    s05_transitions,
    s06_hysteresis,
    s07_strategies,
    s08_stability,
    s08b_limb_note,
    s09_figures,
    s10_report,
)
from experiment.article1_muscle.common import N_JOBS_DEFAULT, append_log


def main() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    parser.add_argument("--from-step", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=11)
    args = parser.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
        if args.from_step <= 0:
            append_log(run_dir, f"resume existing run-dir without recreating package: {run_dir}")
    elif args.from_step > 0:
        run_dir = s00_setup.current_run()
    else:
        run_dir = s00_setup.main()

    steps = [
        (0, "setup / archive audit", lambda: None if args.from_step > 0 or args.run_dir else None),
        (1, "dt diagnosis vs SpikingNN", lambda: s01_dt_diagnosis.main(args.n_jobs)),
        (2, "dt convergence / scheme fixed", lambda: s02_convergence.main(args.n_jobs)),
        (3, "synthetic muscle metric tests", lambda: s03_synthetic_tests.main()),
        (4, "static muscle map", lambda: s04_map.main(args.n_jobs)),
        (5, "transitions", lambda: s05_transitions.main(args.n_jobs)),
        (6, "hysteresis", lambda: s06_hysteresis.main(args.n_jobs)),
        (7, "strategies vs step control", lambda: s07_strategies.main(args.n_jobs)),
        (8, "long-run / IC / perturbations", lambda: s08_stability.main(args.n_jobs)),
        (9, "limb rotation note", lambda: s08b_limb_note.main()),
        (10, "figures", lambda: s09_figures.main()),
        (11, "manuscript / package / zip", lambda: s10_report.main(run_dir)),
    ]
    append_log(run_dir, f"start article1_muscle n_jobs={args.n_jobs} from={args.from_step} stop={args.stop_after}")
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
    append_log(run_dir, "all article1_muscle steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
