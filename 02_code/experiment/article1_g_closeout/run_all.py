"""Closeout pipeline. Inputs: three immutable 184224 zips / extracted run. New run_id."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_g_closeout import (
    s00_setup, s01_synth, s02_map, s03_dt, s04_factorial, s05_switches,
    s06_figures, s07_manuscript, s08_verify, s09_package,
)
from experiment.article1_g_closeout.common import CURRENT, N_JOBS_MAP, SRC_RUN, append_log
from experiment.article1_g_closeout.s09_package import _link_tree


def main() -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=N_JOBS_MAP)
    p.add_argument("--from-step", type=int, default=0)
    p.add_argument("--stop-after", type=int, default=9)
    args = p.parse_args()
    if args.run_dir:
        run_dir = Path(args.run_dir)
        CURRENT.write_text(str(run_dir), encoding="utf-8")
    elif args.from_step > 0:
        run_dir = s00_setup.current_run()
    else:
        run_dir = s00_setup.main()
    if args.from_step <= 0:
        n = _link_tree(SRC_RUN / "traces", run_dir / "traces")
        append_log(run_dir, f"linked source traces n={n}")
    steps = [
        (0, "setup", lambda: None),
        (1, "synth", lambda: s01_synth.main()),
        (2, "map reprocess", lambda: s02_map.main()),
        (3, "dt + factorial dt n=200", lambda: s03_dt.main(args.n_jobs)),
        (4, "factorial 2x2", lambda: s04_factorial.main()),
        (5, "switches + fixsig 36-42", lambda: s05_switches.main(args.n_jobs)),
        (6, "figures", lambda: s06_figures.main()),
        (7, "manuscript", lambda: s07_manuscript.main()),
        (8, "QA verification", lambda: s08_verify.main()),
        (9, "package zips + external manifest", lambda: s09_package.main(run_dir)),
    ]
    append_log(run_dir, f"start closeout n_jobs={args.n_jobs} from={args.from_step}")
    for n, title, fn in steps:
        if n < args.from_step or n > args.stop_after:
            continue
        if n == 0:
            append_log(run_dir, f"done 0 setup {run_dir.name}")
            continue
        append_log(run_dir, f"begin {n} {title}")
        fn()
        append_log(run_dir, f"done {n} {title}")
    append_log(run_dir, "closeout finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
