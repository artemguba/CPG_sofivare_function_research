"""Execute the corrected Article 1 analysis in a new isolated run."""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_additional import (
    s00_train_corrected_metric as s00,
    s01_run_corrected_static as s01,
    s02_extract_direct_metrics as s02,
    s03_run_corrected_robustness as s03,
    s04_run_transition_experiment as s04,
    s05_run_hysteresis_experiment as s05,
    s06_analyze_stability as s06,
    s07_make_publication_figures as s07,
    s08_write_corrected_report as s08,
)
from experiment.article1_additional.common import (
    CONFIRM_ROOT,
    N_JOBS_DEFAULT,
    PROJECT_ROOT,
    append_log,
    git_commit,
    make_run_dir,
    write_environment,
    write_json,
)
from experiment.article1_additional.test_corrected_metrics import CorrectedMetricTests


def _ensure_dirs(run_dir: Path) -> None:
    for name in (
        "models",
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


def _copy_sources(run_dir: Path) -> None:
    src = Path(__file__).resolve().parent
    mapping = {
        "00_train_corrected_metric.py": "s00_train_corrected_metric.py",
        "01_run_corrected_static.py": "s01_run_corrected_static.py",
        "02_extract_direct_metrics.py": "s02_extract_direct_metrics.py",
        "03_run_corrected_robustness.py": "s03_run_corrected_robustness.py",
        "04_run_transition_experiment.py": "s04_run_transition_experiment.py",
        "05_run_hysteresis_experiment.py": "s05_run_hysteresis_experiment.py",
        "06_analyze_stability.py": "s06_analyze_stability.py",
        "07_make_publication_figures.py": "s07_make_publication_figures.py",
        "08_write_corrected_report.py": "s08_write_corrected_report.py",
        "common.py": "common.py",
        "run_all_corrected.py": "run_all_corrected.py",
        "test_corrected_metrics.py": "test_corrected_metrics.py",
    }
    for destination, source in mapping.items():
        shutil.copy2(src / source, run_dir / "scripts" / destination)
    shutil.copy2(PROJECT_ROOT / "experiment" / "metrics.py", run_dir / "scripts" / "_source_metrics.py")
    shutil.copy2(PROJECT_ROOT / "experiment" / "ml_metrics.py", run_dir / "scripts" / "_source_ml_metrics.py")
    shutil.copy2(
        PROJECT_ROOT / "portable_mode_pipeline_bundle" / "_muscle_plv_worker.py",
        run_dir / "scripts" / "_source_muscle_plv_worker.py",
    )


def _run_metric_tests(run_dir: Path) -> dict:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CorrectedMetricTests)
    result = unittest.TestResult()
    suite.run(result)
    payload = {
        "tests_run": result.testsRun,
        "failures": [str(x[1]) for x in result.failures],
        "errors": [str(x[1]) for x in result.errors],
        "passed": result.wasSuccessful(),
    }
    write_json(run_dir / "qa" / "corrected_metric_tests.json", payload)
    if not result.wasSuccessful():
        raise RuntimeError(f"Corrected metric tests failed: {payload}")
    return payload


def main() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--n-jobs", type=int, default=N_JOBS_DEFAULT)
    parser.add_argument("--from-step", type=int, default=0)
    parser.add_argument("--reuse-static-run", default=None)
    args = parser.parse_args()

    commit, dirty = git_commit()
    run_dir = Path(args.run_dir) if args.run_dir else make_run_dir(commit)
    _ensure_dirs(run_dir)
    write_environment(run_dir)
    _copy_sources(run_dir)
    write_json(
        run_dir / "manifest.json",
        {
            "run_id": run_dir.name,
            "package": "article1_additional_analysis_corrected",
            "metric_version": "corrected_phase_activity_gate_v4",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_commit": commit,
            "dirty_tree": dirty,
            "confirm_source_read_only": str(CONFIRM_ROOT),
            "domain_pA": [0.0, 20.0],
            "static_window_ms": 5000,
            "dynamic_window_ms": 2000,
            "n_jobs": args.n_jobs,
            "command": sys.argv,
        },
    )

    static_model = run_dir / "models" / "histgb_corrected_static_5s.joblib"
    dynamic_model = run_dir / "models" / "histgb_corrected_dynamic_2s.joblib"
    reuse_static = Path(args.reuse_static_run) if args.reuse_static_run else None
    steps = [
        (0, "metric tests", lambda: _run_metric_tests(run_dir), None),
        (1, "corrected model training", lambda: s00.main(run_dir), None),
        (
            2,
            "corrected static map",
            lambda: s01.main(run_dir, args.n_jobs, reuse_static),
            static_model,
        ),
        (3, "direct metric validation", lambda: s02.main(run_dir, args.n_jobs), static_model),
        (4, "center boundary robustness", lambda: s03.main(run_dir, args.n_jobs), static_model),
        (5, "corrected reachability", lambda: s04.main(run_dir, args.n_jobs), dynamic_model),
        (6, "corrected sweep rate", lambda: s05.main(run_dir, args.n_jobs), dynamic_model),
        (7, "corrected stability", lambda: s06.main(run_dir, args.n_jobs), dynamic_model),
        (8, "publication figures", lambda: s07.main(run_dir), None),
        (9, "corrected report", lambda: s08.main(run_dir), None),
    ]
    append_log(run_dir, f"start corrected pipeline n_jobs={args.n_jobs}")
    for number, title, function, model in steps:
        if number < args.from_step:
            append_log(run_dir, f"skip {number} {title}")
            continue
        if model is not None:
            if not model.is_file():
                raise FileNotFoundError(model)
            os.environ["CPG_HISTGB_MODEL"] = str(model.resolve())
        else:
            os.environ.pop("CPG_HISTGB_MODEL", None)
        append_log(run_dir, f"begin {number} {title}")
        try:
            function()
        except Exception as exc:
            append_log(run_dir, f"FAIL {number} {title}: {exc!r}")
            raise
        append_log(run_dir, f"done {number} {title}")
        _copy_sources(run_dir)
    append_log(run_dir, "all corrected steps finished")
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
