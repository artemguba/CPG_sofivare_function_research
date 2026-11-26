from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_final.common import ATLAS_RUN, CURRENT, PKG, PLAN_PATH, SUBDIRS, git_state, sha256_file, write_json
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
    fix_plan = Path(__file__).resolve().parent / "analysis_plan_g_fix_1824_frozen.md"
    if fix_plan.exists():
        shutil.copy2(fix_plan, run / "01_frozen_plan" / fix_plan.name)
    write_json(run / "01_frozen_plan" / "plan_freeze.json", {
        "sha256": sha256_file(run / "01_frozen_plan" / PLAN_PATH.name),
        "fix_plan_sha256": sha256_file(run / "01_frozen_plan" / fix_plan.name) if fix_plan.exists() else None,
        "copied_utc": datetime.now(timezone.utc).isoformat(),
        "source_zip": "20261013_171512_b6e22e42d245.zip",
        "source_zip_untouched": True,
    })
    (run / "01_frozen_plan" / "deviations_log.md").write_text("# Deviations\n\nNone at start.\n", encoding="utf-8")
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    environment(run)
    write_json(run / "00_input_audit" / "prior.json", {
        "atlas_run": str(ATLAS_RUN), "role": "exploratory_data_not_rules",
        "note": "previous zip omitted traces; this run saves 1 ms F_F,F_E npz for main series",
    })
    append_log(run, f"g_final setup: run={run.name}")
    return run


if __name__ == "__main__":
    main()
