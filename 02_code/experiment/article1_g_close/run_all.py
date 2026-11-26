"""Sequential close-out: conv → synth → confirm → stats → figures → math → report."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_g_close import (
    s00_setup,
    s01_convergence,
    s02_phase_synth,
    s03_confirm,
    s04_stats,
    s05_figures,
    s06_math,
    s07_report,
)
from experiment.article1_g_close.common import N_JOBS_MAP, append_log


def main() -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=N_JOBS_MAP)
    p.add_argument("--from-step", type=int, default=0)
    p.add_argument("--stop-after", type=int, default=7)
    args = p.parse_args()
    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif args.from_step > 0:
        run_dir = s00_setup.current_run()
    else:
        run_dir = s00_setup.main()
    steps = [
        (0, "setup", lambda: None),
        (1, "dt convergence / choose step", lambda: s01_convergence.main(args.n_jobs)),
        (2, "phase synthetic tests", lambda: s02_phase_synth.main()),
        (3, "confirm 33x60", lambda: s03_confirm.main(args.n_jobs)),
        (4, "stats / McNemar / identity", lambda: s04_stats.main()),
        (5, "figures", lambda: s05_figures.main()),
        (6, "math derivation", lambda: s06_math.main()),
        (7, "manuscript / zip", lambda: s07_report.main(run_dir)),
    ]
    append_log(run_dir, f"start g_close n_jobs={args.n_jobs} from={args.from_step} stop={args.stop_after}")
    for n, title, fn in steps:
        if n < args.from_step or n > args.stop_after:
            append_log(run_dir, f"skip {n} {title}")
            continue
        if n == 0:
            append_log(run_dir, f"done {n} {title} (run={run_dir.name})")
            continue
        append_log(run_dir, f"begin {n} {title}")
        fn()
        append_log(run_dir, f"done {n} {title}")
    append_log(run_dir, "all article1_g_close steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
