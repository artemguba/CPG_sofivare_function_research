"""protocol_lock.json — written before new simulations."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_final.classify import FROZEN
from experiment.article1_g_uniform.common import (
    CODE_VERSION, DT_CONTROL_G5, DT_FINE_MS, DT_MS, EXTRA100_RULE, NOISE_REL, SCORE_MS,
    SRC_RUN, SRC_ZIP_SHA, STATIC_MS, TOL, WARMUP_MS, WORKING_POINT_RULE,
)
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import PROJECT_ROOT, append_log, sha256_file, write_json

LOCK_FILES = (
    "experiment/article1_muscle/model.py",
    "experiment/article1_g_final/jobs.py",
    "experiment/article1_g_final/scoring.py",
    "experiment/article1_g_final/classify.py",
    "experiment/article1_g_final/common.py",
    "experiment/article1_map200/scoring.py",
)


def main() -> dict:
    run = current_run()
    files = {}
    for rel in LOCK_FILES:
        p = PROJECT_ROOT / rel
        files[rel] = {"sha256": sha256_file(p) if p.exists() else None, "bytes": p.stat().st_size if p.exists() else None}
    lock = {
        "locked_utc": datetime.now(timezone.utc).isoformat(),
        "code_version": CODE_VERSION,
        "source_run_id": SRC_RUN.name,
        "source_zip_sha256": SRC_ZIP_SHA,
        "object": "F_flex(t), F_ext(t) only",
        "forbidden": ["CPG_spikes", "limb", "synapse_weights", "hysteresis", "new_current_switches"],
        "simulation": {
            "duration_ms": STATIC_MS,
            "warmup_discarded_ms": WARMUP_MS,
            "score_ms": SCORE_MS,
            "dt_ms": DT_MS,
            "scheme": "fixed",
            "rec_dt_ms": 1.0,
            "noise": "relative",
            "noise_percent": NOISE_REL,
            "sigma_k": "0.05 * max(|J_k|, 1)",
            "physical_noise_intensity": "scheme=fixed uses sqrt(DT_REF/dt) so intensity is independent of dt",
        },
        "classifier": {
            "module": "experiment.article1_g_final.classify",
            "function": "atlas_type",
            "frozen": "2026-10-13 18:24",
            "features": "experiment.article1_g_final.scoring.score_static_rec",
            "thresholds": FROZEN,
            "not_retuned_on_new_map": True,
        },
        "phase_undefined": "NA, never 0",
        "rng": {
            "survey_old_seed0": 110000,
            "diag_old_seed0": 120000,
            "g5_new_seed0": 300000,
            "local_new_seed0": 400000,
            "pt_20_20_new_seed0": 410000,
            "dt_new_seed0": 420000,
            "seed_reuse_across_cells": True,
        },
        "tol_dt": TOL,
        "dt_fine_ms": DT_FINE_MS,
        "extra100_rule": EXTRA100_RULE,
        "working_point_rule": WORKING_POINT_RULE,
        "dt_control_g5_predeclared": [list(p) for p in DT_CONTROL_G5],
        "file_sha256": files,
        "note": "Old runs credited only if this protocol matches and the NPZ exists.",
    }
    write_json(run / "01_frozen_plan" / "protocol_lock.json", lock)
    write_json(run / "06_statistics" / "protocol_lock.json", lock)
    append_log(run, "s01: protocol_lock written before new jobs")
    return lock


if __name__ == "__main__":
    main()
