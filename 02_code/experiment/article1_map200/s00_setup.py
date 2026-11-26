"""Versioned map200 package. Do not overwrite prior archives."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_map200.common import (
    CURRENT,
    GEXT_RUN,
    MUSCLE_RUN,
    PKG,
    PLAN_PATH,
    SUBDIRS,
    git_state,
    sha256_file,
    write_json,
)
from experiment.article1_muscle.common import append_log, environment


def current_run() -> Path:
    return Path(CURRENT.read_text(encoding="utf-8").strip())


def make_run(tag: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = PKG / f"{stamp}_{(tag or 'nogit')[:12]}"
    for name in SUBDIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def main() -> Path:
    gs = git_state()
    run = make_run(gs.get("commit"))
    PKG.mkdir(parents=True, exist_ok=True)
    CURRENT.write_text(str(run), encoding="utf-8")
    dst = run / "01_frozen_plan" / PLAN_PATH.name
    shutil.copy2(PLAN_PATH, dst)
    write_json(
        run / "01_frozen_plan" / "plan_freeze.json",
        {
            "plan_file": PLAN_PATH.name,
            "sha256": sha256_file(dst),
            "copied_utc": datetime.now(timezone.utc).isoformat(),
            "muscle_run": str(MUSCLE_RUN),
            "gext_run": str(GEXT_RUN),
        },
    )
    (run / "01_frozen_plan" / "deviations_log.md").write_text(
        "# Deviations\n\nNone at start. Driver i_max=250 (headroom above 200); default muscle clip [0,20] unchanged.\n",
        encoding="utf-8",
    )
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    environment(run)
    write_json(
        run / "00_input_audit" / "prior_packages.json",
        {"muscle_run": str(MUSCLE_RUN), "gext_run": str(GEXT_RUN), "gext_exists": GEXT_RUN.exists()},
    )
    append_log(run, f"map200 setup: run={run.name}")
    return run


if __name__ == "__main__":
    main()
