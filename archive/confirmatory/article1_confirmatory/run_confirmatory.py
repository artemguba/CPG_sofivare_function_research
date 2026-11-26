"""Launch isolated article-1 confirmatory simulations. Does not overwrite output/."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit() -> tuple[str | None, bool]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=PROJECT_ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return commit, dirty
    except Exception:
        return None, False


def _make_run_dir(commit: str | None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = (commit or "nogit")[:12]
    run_id = f"{stamp}_{tag}"
    root = PROJECT_ROOT / "article1_revalidation" / run_id
    for name in ("raw", "processed", "figures", "stats", "manuscript_patch", "qa"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def _write_manifest(run_dir: Path, run_id: str, commit: str | None, dirty: bool, command: list[str]) -> None:
    model = PROJECT_ROOT / "output" / "models" / "histgb_dc_labeled.joblib"
    manifest = {
        "run_id": run_id,
        "protocol_id": "article1_confirmatory",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": commit,
        "dirty_worktree": dirty,
        "commit_note": "new confirmatory baseline of the current tree; not the historical v6/v7 commit",
        "command": command,
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "model_path": str(model),
        "model_hash": _sha256(model) if model.is_file() else None,
        "classifier_valid_domain_pA": [0.0, 20.0],
        "metric_threshold": 0.70,
        "writes_to_original_output": False,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (run_dir / "qa" / "provenance_report.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="all",
        choices=(
            "tests",
            "v6",
            "v6_longrun",
            "v7_hysteresis",
            "v7_map",
            "v7_interventions",
            "v7_windows",
            "all",
        ),
    )
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--skip-dev-interventions", action="store_true")
    args = parser.parse_args()

    commit, dirty = _git_commit()
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        run_id = run_dir.name
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir = _make_run_dir(commit)
        run_id = run_dir.name
    _write_manifest(run_dir, run_id, commit, dirty, sys.argv)
    (run_dir / "qa" / "progress.json").write_text(
        json.dumps({"stage": args.stage, "status": "started"}, indent=2),
        encoding="utf-8",
    )

    from experiment.article1_confirmatory.tests import run_all

    test_results = run_all()
    (run_dir / "qa" / "unit_tests.json").write_text(
        json.dumps(test_results, indent=2), encoding="utf-8"
    )
    if args.stage == "tests":
        failed = [k for k, v in test_results.items() if v != "PASS"]
        return 1 if failed else 0

    n_jobs = args.n_jobs
    if args.stage in ("v6", "all"):
        from experiment.article1_confirmatory.v6_narrow import run_narrow_v6

        summary = run_narrow_v6(run_dir, run_id, n_jobs=n_jobs)
        (run_dir / "qa" / "v6_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    if args.stage in ("v6_longrun", "all"):
        from experiment.article1_confirmatory.v6_longrun import run_longrun

        run_longrun(run_dir, run_id, n_jobs=n_jobs)
    if args.stage in ("v7_hysteresis", "all"):
        from experiment.article1_confirmatory.v7_protocols import run_hysteresis_block

        run_hysteresis_block(run_dir, run_id, n_jobs=n_jobs)
    if args.stage in ("v7_map", "all"):
        from experiment.article1_confirmatory.v7_protocols import run_transition_map

        run_transition_map(run_dir, run_id, n_jobs=n_jobs)
    if args.stage in ("v7_interventions", "all"):
        from experiment.article1_confirmatory.v7_protocols import run_interventions

        run_interventions(
            run_dir,
            run_id,
            n_jobs=n_jobs,
            confirmatory_only=args.skip_dev_interventions,
        )
    if args.stage in ("v7_windows", "all"):
        from experiment.article1_confirmatory.v7_protocols import run_window_ood

        run_window_ood(run_dir, run_id, n_jobs=n_jobs)

    (run_dir / "qa" / "progress.json").write_text(
        json.dumps({"stage": args.stage, "status": "finished"}, indent=2),
        encoding="utf-8",
    )
    print(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
