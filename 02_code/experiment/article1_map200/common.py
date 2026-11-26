"""Map 0–200: frozen article thresholds, driver clip 250, resource caps."""
from __future__ import annotations

import os
from pathlib import Path

from experiment.article1_muscle.common import *  # noqa: F401,F403
from experiment.article1_muscle.common import PROJECT_ROOT

PKG = PROJECT_ROOT / "article1_map200_revision"
PLAN_PATH = Path(__file__).resolve().parent / "analysis_plan_map200_frozen.md"
CURRENT = PKG / "CURRENT_RUN.txt"
MUSCLE_RUN = PROJECT_ROOT / "article1_muscle_revision" / "20261005_222327_b6e22e42d245"
GEXT_RUN = PROJECT_ROOT / "article1_g_ext_revision" / "20261006_191957_b6e22e42d245"

DT_MS = 0.025
DT_CONV = (0.025, 0.0125, 0.00625)
REC_SCORE_MS = 1.0
REC_SAVE_MS = 4.0
STATIC_MS = 10_000.0
SCORE_MS = 5_000.0

I_APPLY_MIN = 0.0
I_APPLY_MAX = 250.0
STUDY_MAX = 200.0
CLIP_CMD_TOL = 2.0

N_SURVEY = 5
N_MID = 12
N_CONFIRM = 60
N_CONV = 12
N_OFFGRID = 400
REFINE_CAP = 250
CONFIRM_CAP = 80

N_JOBS_MAP = max(1, min(12, (os.cpu_count() or 8) - 8))
N_JOBS_FINE_DT = max(1, min(6, (os.cpu_count() or 8) - 12))

SEED0 = {
    "current": 85000,
    "conv": 85100,
    "compare": 81000,
    "survey": 86000,
    "mid": 87000,
    "confirm": 88000,
}

CHECK_I = (0.0, 80.0, 100.0, 150.0, 200.0)
CONV_POINTS = (
    (0.0, 0.0),
    (7.0, 7.0),
    (8.0, 8.0),
    (14.0, 14.0),
    (20.0, 20.0),
    (38.75, 33.25),
    (40.0, 40.0),
    (50.0, 50.0),
    (80.0, 80.0),
    (100.0, 100.0),
    (150.0, 150.0),
    (200.0, 200.0),
)
COMPARE_POINTS = (
    (0.0, 0.0),
    (7.0, 7.0),
    (8.0, 8.0),
    (12.0, 12.0),
    (20.0, 20.0),
    (36.0, 36.0),
    (38.75, 33.25),
    (40.0, 40.0),
)
REPRO_STOP = {"freq_hz": 0.01, "plv": 0.005, "phase_error_deg": 1.0, "amp_flex": 0.05}
PRACTICAL_DT = {"freq_hz": 0.15, "p": 0.10}

SUBDIRS = (
    "00_input_audit",
    "01_frozen_plan",
    "02_code",
    "03_tests",
    "04_numerics",
    "05_processed",
    "06_statistics",
    "07_figure_source_data",
    "08_figures_main/pdf",
    "08_figures_main/svg",
    "08_figures_main/png",
    "09_figures_supplement/pdf",
    "09_figures_supplement/svg",
    "09_figures_supplement/png",
    "10_manuscript",
    "11_reproducibility",
    "12_qa",
    "raw",
    "traces",
)


def n_jobs_for_dt(dt_ms: float, requested: int | None = None) -> int:
    cpu = os.cpu_count() or 8
    req = N_JOBS_MAP if requested is None else int(requested)
    if dt_ms <= 0.007:
        return max(1, min(req, N_JOBS_FINE_DT, max(1, cpu - 12)))
    return max(1, min(req, N_JOBS_MAP, max(1, cpu - 8)))


def jd_from_currents(i_f: float, i_e: float) -> tuple[float, float]:
    return round(0.5 * (i_f + i_e), 6), round(i_f - i_e, 6)
