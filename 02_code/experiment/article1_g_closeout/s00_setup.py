from __future__ import annotations

import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_closeout.common import (
    CURRENT, PKG, PLAN_PATH, SRC_RUN, SRC_ZIP_SHA, SRC_ZIPS, SUBDIRS, sha256_file, write_json,
)
from experiment.article1_muscle.common import append_log, environment, git_state

_RUN_OVERRIDE: Path | None = None


def set_current_run(path: Path | str | None) -> Path | None:
    """In-process run pointer. Does not write CURRENT_RUN.txt (clean unpack must not)."""
    global _RUN_OVERRIDE
    _RUN_OVERRIDE = Path(path).resolve() if path else None
    return _RUN_OVERRIDE


def current_run() -> Path:
    if _RUN_OVERRIDE is not None:
        return _RUN_OVERRIDE
    env = os.environ.get("ARTICLE1_RUN")
    if env:
        return Path(env).expanduser().resolve()
    if CURRENT.exists():
        return Path(CURRENT.read_text(encoding="utf-8").strip())
    raise FileNotFoundError(
        "No run directory: set ARTICLE1_RUN or pass --run-dir. "
        "Do not rely on an external CURRENT_RUN.txt from another machine."
    )


def main() -> Path:
    gs = git_state()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run = PKG / f"{stamp}_{(gs.get('commit') or 'nogit')[:12]}"
    PKG.mkdir(parents=True, exist_ok=True)
    for name in SUBDIRS:
        (run / name).mkdir(parents=True, exist_ok=True)
    CURRENT.write_text(str(run), encoding="utf-8")
    set_current_run(run)
    shutil.copy2(PLAN_PATH, run / "01_frozen_plan" / PLAN_PATH.name)
    (run / "01_frozen_plan" / "deviations_log.md").write_text(
        "# Deviations from analysis_plan_frozen.md\n\nNone at start.\n", encoding="utf-8"
    )
    env = environment(run)
    audit = {"src_run": str(SRC_RUN), "src_zips": {}, "untouched": True}
    for z in SRC_ZIPS:
        rec = {"exists": z.exists(), "bytes": z.stat().st_size if z.exists() else None,
               "sha256": sha256_file(z) if z.exists() else None,
               "expected": SRC_ZIP_SHA.get(z.name),
               "match": (sha256_file(z) == SRC_ZIP_SHA.get(z.name)) if z.exists() else False}
        audit["src_zips"][z.name] = rec
        if z.exists() and rec["sha256"] != SRC_ZIP_SHA.get(z.name):
            raise RuntimeError(f"immutable zip hash mismatch: {z.name}")
        if not z.exists():
            raise RuntimeError(f"immutable zip missing: {z}")
    write_json(run / "00_input_audit" / "source_archives.json", audit)
    write_json(run / "01_frozen_plan" / "plan_freeze.json", {
        "sha256": sha256_file(run / "01_frozen_plan" / PLAN_PATH.name),
        "copied_utc": datetime.now(timezone.utc).isoformat(),
    })
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    append_log(run, f"closeout setup run={run.name} env_py={env.get('python','')[:20]}")
    return run


if __name__ == "__main__":
    main()
