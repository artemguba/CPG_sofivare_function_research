"""Create versioned G package; freeze plan; do not overwrite sources."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g.common import (
    G_CURRENT,
    G_PACKAGE,
    G_PLAN_PATH,
    G_SUBDIRS,
    MUSCLE_RUN,
    git_state,
    log_deviation,
    sha256_file,
    write_json,
)
from experiment.article1_muscle.common import append_log, environment


def current_run() -> Path:
    return Path(G_CURRENT.read_text(encoding="utf-8").strip())


def make_g_run(tag: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = G_PACKAGE / f"{stamp}_{(tag or 'nogit')[:12]}"
    for name in G_SUBDIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def main() -> Path:
    gs = git_state()
    run = make_g_run(gs.get("commit"))
    G_PACKAGE.mkdir(parents=True, exist_ok=True)
    G_CURRENT.write_text(str(run), encoding="utf-8")
    dst = run / "01_frozen_plan" / G_PLAN_PATH.name
    shutil.copy2(G_PLAN_PATH, dst)
    write_json(
        run / "01_frozen_plan" / "plan_freeze.json",
        {
            "plan_file": G_PLAN_PATH.name,
            "sha256": sha256_file(dst),
            "copied_utc": datetime.now(timezone.utc).isoformat(),
            "muscle_run": str(MUSCLE_RUN),
            "note": "План G записан до новых симуляций. Пороги muscle_working не менялись.",
        },
    )
    (run / "01_frozen_plan" / "deviations_log.md").write_text("# Deviations from G frozen plan\n\nNone at start.\n", encoding="utf-8")
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    environment(run)
    write_json(
        run / "00_input_audit" / "muscle_package.json",
        {"muscle_run": str(MUSCLE_RUN), "exists": MUSCLE_RUN.exists(), "map_runs": str(MUSCLE_RUN / "raw" / "map_runs.csv")},
    )
    append_log(run, f"G setup: run={run.name}")
    return run


if __name__ == "__main__":
    main()
