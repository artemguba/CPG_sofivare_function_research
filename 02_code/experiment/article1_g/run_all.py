"""One-command article G pipeline. Does not overwrite the 5 Oct muscle package."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_g import (
    s00_setup,
    s01_weight_tests,
    s02_phase,
    s03_weight_map,
    s04_transitions,
    s05_hysteresis,
    s06_feedback_limb,
    s07_figures,
    s08_report,
)
from experiment.article1_g.common import N_JOBS_DEFAULT, append_log


def main() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    parser.add_argument("--from-step", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=8)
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
        (0, "setup / freeze plan", lambda: None),
        (1, "weight implementation tests", lambda: s01_weight_tests.main()),
        (2, "phase 1:1 tests + current-map layers", lambda: s02_phase.main()),
        (3, "static weight map + dt check", lambda: s03_weight_map.main(args.n_jobs)),
        (4, "s transitions", lambda: s04_transitions.main(args.n_jobs)),
        (5, "s hysteresis / long hold if needed", lambda: s05_hysteresis.main(args.n_jobs)),
        (6, "feedback / limb / traces / current units", lambda: s06_feedback_limb.main(args.n_jobs)),
        (7, "figures", lambda: s07_figures.main()),
        (8, "manuscript / package / zip", lambda: s08_report.main(run_dir)),
    ]
    append_log(run_dir, f"start article1_g n_jobs={args.n_jobs} from={args.from_step} stop={args.stop_after}")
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
    append_log(run_dir, "all article1_g steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
