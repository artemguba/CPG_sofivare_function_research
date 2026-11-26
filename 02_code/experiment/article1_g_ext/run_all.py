"""One-command extended current-map pipeline. Does not overwrite Oct 5 or G-weight packages."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_g_ext import (
    s00_setup,
    s01_reproduce,
    s02_survey,
    s03_band,
    s04_confirm,
    s05_sensitivity,
    s06_figures,
    s07_report,
)
from experiment.article1_g_ext.common import N_JOBS_DEFAULT, append_log


def main() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    parser.add_argument("--from-step", type=int, default=0)
    parser.add_argument("--stop-after", type=int, default=7)
    args = parser.parse_args()

    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif args.from_step > 0:
        run_dir = s00_setup.current_run()
    else:
        run_dir = s00_setup.main()

    steps = [
        (0, "setup / freeze plan", lambda: None),
        (1, "reproduce Oct 5 points (stop on mismatch)", lambda: s01_reproduce.main()),
        (2, "survey 0-40 step 4", lambda: s02_survey.main(args.n_jobs)),
        (3, "band / upper edge / refine 12-seed", lambda: s03_band.main(args.n_jobs)),
        (4, "confirm 60-seed", lambda: s04_confirm.main(args.n_jobs)),
        (5, "sensitivity / 30s / dt", lambda: s05_sensitivity.main(args.n_jobs)),
        (6, "figures", lambda: s06_figures.main()),
        (7, "report / zip", lambda: s07_report.main(run_dir)),
    ]
    append_log(run_dir, f"start article1_g_ext n_jobs={args.n_jobs} from={args.from_step} stop={args.stop_after}")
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
    append_log(run_dir, "all article1_g_ext steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
