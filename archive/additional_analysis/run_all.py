"""Create an isolated run directory and execute scripts 01–07 in order."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_additional.common import (
    CONFIRM_ROOT,
    HISTGB_PATH,
    N_JOBS_DEFAULT,
    PACKAGE_ROOT,
    PROJECT_ROOT,
    append_log,
    git_commit,
    make_run_dir,
    sha256_file,
    write_environment,
    write_json,
)
from experiment.article1_additional import (
    s01_validate_existing_results as s01,
    s02_extract_direct_metrics as s02,
    s03_analyze_static_robustness as s03,
    s04_run_transition_experiment as s04,
    s05_run_hysteresis_experiment as s05,
    s06_analyze_stability as s06,
    s07_make_publication_figures as s07,
)

SCRIPT_COPY = [
    ("01_validate_existing_results.py", s01),
    ("02_extract_direct_metrics.py", s02),
    ("03_analyze_static_robustness.py", s03),
    ("04_run_transition_experiment.py", s04),
    ("05_run_hysteresis_experiment.py", s05),
    ("06_analyze_stability.py", s06),
    ("07_make_publication_figures.py", s07),
]


def _copy_scripts(run_dir: Path) -> None:
    src_dir = Path(__file__).resolve().parent
    mapping = {
        "01_validate_existing_results.py": "s01_validate_existing_results.py",
        "02_extract_direct_metrics.py": "s02_extract_direct_metrics.py",
        "03_analyze_static_robustness.py": "s03_analyze_static_robustness.py",
        "04_run_transition_experiment.py": "s04_run_transition_experiment.py",
        "05_run_hysteresis_experiment.py": "s05_run_hysteresis_experiment.py",
        "06_analyze_stability.py": "s06_analyze_stability.py",
        "07_make_publication_figures.py": "s07_make_publication_figures.py",
        "common.py": "common.py",
        "run_all.py": "run_all.py",
    }
    for dst_name, src_name in mapping.items():
        shutil.copy2(src_dir / src_name, run_dir / "scripts" / dst_name)


def main() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    parser.add_argument("--from-step", type=int, default=1)
    args = parser.parse_args()

    commit, dirty = git_commit()
    run_dir = Path(args.run_dir) if args.run_dir else make_run_dir(commit)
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
    ):
        (run_dir / name).mkdir(parents=True, exist_ok=True)

    write_environment(run_dir)
    _copy_scripts(run_dir)
    manifest = {
        "run_id": run_dir.name,
        "package": "article1_additional_analysis",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "dirty_tree": dirty,
        "confirm_source": str(CONFIRM_ROOT),
        "histgb_sha256": sha256_file(HISTGB_PATH) if HISTGB_PATH.is_file() else None,
        "domain": "0-20 pA",
        "does_not_overwrite": ["output/", "article1_revalidation/"],
        "n_jobs": args.n_jobs,
        "command": sys.argv,
    }
    write_json(run_dir / "manifest.json", manifest)
    append_log(run_dir, f"start {run_dir.name} n_jobs={args.n_jobs}")

    steps = [
        (1, "01 validate existing", lambda: s01.main(run_dir)),
        (2, "02 direct metrics", lambda: s02.main(run_dir, args.n_jobs)),
        (3, "03 static robustness", lambda: s03.main(run_dir)),
        (4, "04 reachability", lambda: s04.main(run_dir, args.n_jobs)),
        (5, "05 hysteresis sweep-rate", lambda: s05.main(run_dir, args.n_jobs)),
        (6, "06 stability", lambda: s06.main(run_dir, args.n_jobs)),
        (7, "07 publication figures", lambda: s07.main(run_dir)),
    ]
    results = {}
    for idx, title, fn in steps:
        if idx < args.from_step:
            append_log(run_dir, f"skip {title}")
            continue
        append_log(run_dir, f"begin {title}")
        try:
            results[title] = fn()
            append_log(run_dir, f"done {title}")
        except Exception as exc:
            append_log(run_dir, f"FAIL {title}: {exc!r}")
            raise

    write_json(run_dir / "qa" / "step_results.json", {k: v for k, v in results.items()})
    append_log(run_dir, "all steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
