"""One-command Article 1 recalculation from direct CPG/muscle metrics."""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_direct import (
    s00_run_synthetic_tests as s00,
    s01_run_static_map as s01,
    s02_run_longrun as s02,
    s03_run_transitions as s03,
    s04_run_hysteresis as s04,
    s05_run_bypass as s05,
    s06_run_onset_basin_perturb as s06,
    s07_make_figures as s07,
    s08_write_report as s08,
    s09_verify_tz as s09,
)
from experiment.article1_direct.common import (
    N_JOBS_DEFAULT,
    PACKAGE_ROOT,
    PROJECT_ROOT,
    append_log,
    git_commit,
    make_run_dir,
    write_environment,
    write_json,
)


def _dirs(run_dir: Path) -> None:
    for name in (
        "processed",
        "stats",
        "figure_source_data",
        "figures/pdf",
        "figures/svg",
        "figures/png",
        "scripts",
        "raw",
        "qa",
        "traces/mismatch",
        "traces/transitions",
        "traces/hysteresis",
        "traces/examples",
    ):
        (run_dir / name).mkdir(parents=True, exist_ok=True)


def _copy_sources(run_dir: Path) -> None:
    package = Path(__file__).resolve().parent
    for source in package.glob("*.py"):
        shutil.copy2(source, run_dir / "scripts" / source.name)


def main() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    parser.add_argument("--from-step", type=int, default=0)
    args = parser.parse_args()

    commit, dirty = git_commit()
    run_dir = Path(args.run_dir) if args.run_dir else make_run_dir(commit)
    _dirs(run_dir)
    _copy_sources(run_dir)
    write_environment(run_dir)
    write_json(
        run_dir / "manifest.json",
        {
            "run_id": run_dir.name,
            "package": "article1_direct_metrics",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_commit": commit,
            "dirty_tree": dirty,
            "domain_pA": [0.0, 20.0],
            "primary_metric": "direct_working_regime_not_M",
            "timing_rule": "Last 5 s of 10 s, or complete 5 s windows of dedicated 60 s simulations.",
            "command": ["python", "-m", "experiment.article1_direct.run_all", "--n-jobs", str(args.n_jobs)],
            "n_jobs": args.n_jobs,
            "package_root": str(PACKAGE_ROOT.relative_to(PROJECT_ROOT)),
        },
    )

    steps = [
        (0, "synthetic PLV tests", lambda: s00.main(run_dir)),
        (1, "direct static map", lambda: s01.main(run_dir, args.n_jobs)),
        (2, "60 s robustness windows", lambda: s02.main(run_dir, args.n_jobs)),
        (3, "60 s transitions + KM", lambda: s03.main(run_dir, args.n_jobs)),
        (4, "hysteresis + sham/reset", lambda: s04.main(run_dir, args.n_jobs)),
        (5, "bypass vs control", lambda: s05.main(run_dir, args.n_jobs)),
        (6, "onset / basin / perturb", lambda: s06.main(run_dir, args.n_jobs)),
        (7, "publication figures", lambda: s07.main(run_dir)),
        (8, "report and checksums", lambda: s08.main(run_dir)),
        (9, "TZ verification", lambda: s09.main(run_dir)),
    ]
    append_log(run_dir, f"start article1_direct n_jobs={args.n_jobs}")
    for number, title, function in steps:
        if number < args.from_step:
            append_log(run_dir, f"skip {number} {title}")
            continue
        append_log(run_dir, f"begin {number} {title}")
        try:
            function()
        except Exception as exc:
            append_log(run_dir, f"FAIL {number} {title}: {exc!r}")
            raise
        append_log(run_dir, f"done {number} {title}")
        _copy_sources(run_dir)
    append_log(run_dir, "all article1_direct steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
