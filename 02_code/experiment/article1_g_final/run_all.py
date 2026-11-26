"""synth -> dt n=200 -> map -> factorial -> switches -> figures -> report."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_g_final import (
    s00_setup, s01_synth, s02_dt, s03_map, s04_factorial, s05_transients, s06_figures, s07_report,
)
from experiment.article1_g_final.common import CURRENT, N_JOBS_MAP, append_log


def main() -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=N_JOBS_MAP)
    p.add_argument("--from-step", type=int, default=0)
    p.add_argument("--stop-after", type=int, default=7)
    args = p.parse_args()
    if args.run_dir:
        run_dir = Path(args.run_dir)
        CURRENT.write_text(str(run_dir), encoding="utf-8")
    elif args.from_step > 0:
        run_dir = s00_setup.current_run()
    else:
        run_dir = s00_setup.main()
    steps = [
        (0, "setup", lambda: None),
        (1, "synth measurement tests", lambda: s01_synth.main()),
        (2, "dt n=200 CI-in-tolerance", lambda: s02_dt.main(args.n_jobs)),
        (3, "map survey+diag+branch", lambda: s03_map.main(args.n_jobs)),
        (4, "factorial current vs noise", lambda: s04_factorial.main(args.n_jobs)),
        (5, "transients / settle / phase", lambda: s05_transients.main(args.n_jobs)),
        (6, "figures", lambda: s06_figures.main()),
        (7, "three-verdict report", lambda: s07_report.main(run_dir)),
    ]
    append_log(run_dir, f"start g_final n_jobs={args.n_jobs} from={args.from_step} stop={args.stop_after}")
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
    append_log(run_dir, "all article1_g_final steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
