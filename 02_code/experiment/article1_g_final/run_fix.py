"""18:24 revision: reprocess tables, fine dt, factorial 2x2, switches without settle, package."""
from __future__ import annotations

import argparse
from pathlib import Path

from experiment.article1_g_final import (
    s00_setup, s01_synth, s08_reprocess, s09_dt_diag, s10_factorial,
    s11_switches, s12_figures, s13_package,
)
from experiment.article1_g_final.common import CURRENT, N_JOBS_MAP, PKG, append_log
from experiment.article1_g_final.s08_reprocess import SRC_NAME


def main() -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=N_JOBS_MAP)
    p.add_argument("--from-step", type=int, default=0)
    p.add_argument("--stop-after", type=int, default=13)
    args = p.parse_args()
    if args.run_dir:
        run_dir = Path(args.run_dir)
        CURRENT.write_text(str(run_dir), encoding="utf-8")
    elif args.from_step > 0:
        run_dir = s00_setup.current_run()
    else:
        run_dir = s00_setup.main()
    src = PKG / SRC_NAME
    append_log(run_dir, f"start g_fix1824 n_jobs={args.n_jobs} from={args.from_step} src={src.name}")
    (run_dir / "00_input_audit" / "source.txt").write_text(
        f"source_run={src}\nsource_zip={src.name}.zip\nuntouched=1\n", encoding="utf-8"
    )
    steps = [
        (0, "setup", lambda: None),
        (1, "synth tests", lambda: s01_synth.main()),
        (8, "reclassify existing runs", lambda: s08_reprocess.main()),
        (9, "dt diagonal 38-42 and ultrafine 40", lambda: s09_dt_diag.main(args.n_jobs)),
        (10, "factorial 2x2 by stage", lambda: s10_factorial.main()),
        (11, "switches early/cycle vs sham", lambda: s11_switches.main()),
        (12, "figures F01-F05 S01-S03", lambda: s12_figures.main()),
        (13, "manuscript and split package", lambda: s13_package.main(run_dir)),
    ]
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
    append_log(run_dir, "all g_fix1824 steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
