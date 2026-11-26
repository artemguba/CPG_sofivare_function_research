"""Versioned close-out package."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_close.common import CURRENT, MAP200_RUN, PKG, PLAN_PATH, SUBDIRS, git_state, sha256_file, write_json
from experiment.article1_muscle.common import append_log, environment


def current_run() -> Path:
    return Path(CURRENT.read_text(encoding="utf-8").strip())


def main() -> Path:
    gs = git_state()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = PKG / f"{stamp}_{(gs.get('commit') or 'nogit')[:12]}"
    PKG.mkdir(parents=True, exist_ok=True)
    for name in SUBDIRS:
        (run / name).mkdir(parents=True, exist_ok=True)
    CURRENT.write_text(str(run), encoding="utf-8")
    shutil.copy2(PLAN_PATH, run / "01_frozen_plan" / PLAN_PATH.name)
    write_json(run / "01_frozen_plan" / "plan_freeze.json", {
        "sha256": sha256_file(run / "01_frozen_plan" / PLAN_PATH.name),
        "copied_utc": datetime.now(timezone.utc).isoformat(),
        "map200": str(MAP200_RUN),
    })
    (run / "01_frozen_plan" / "deviations_log.md").write_text("# Deviations\n\nNone at start.\n", encoding="utf-8")
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    environment(run)
    append_log(run, f"g_close setup: run={run.name}")
    return run


if __name__ == "__main__":
    main()
