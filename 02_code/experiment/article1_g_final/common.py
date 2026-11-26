"""Frozen constants for the 13.10.2026 final TZ."""
from __future__ import annotations

import os
from pathlib import Path

from experiment.article1_muscle.common import *  # noqa: F401,F403
from experiment.article1_muscle.common import PROJECT_ROOT

PKG = PROJECT_ROOT / "article1_g_final_revision"
PLAN_PATH = Path(__file__).resolve().parent / "analysis_plan_g_final_frozen.md"
CURRENT = PKG / "CURRENT_RUN.txt"
ATLAS_RUN = PROJECT_ROOT / "article1_g_atlas_revision" / "20261012_210829_b6e22e42d245"
CLOSE_RUN = PROJECT_ROOT / "article1_g_close_revision" / "20261012_152708_b6e22e42d245"

DT_MS_CAND = (0.025, 0.0125, 0.00625)
DT_MS_FINER = 0.003125
REC_SCORE_MS = 1.0
STATIC_MS = 10_000.0
SCORE_MS = 5_000.0
WARMUP_MS = 5_000.0
I_APPLY_MIN, I_APPLY_MAX = 0.0, 250.0
PULSE_THR = 0.25
T_PRE_MS = 8_000.0
T_POST_MS = 20_000.0
T_SWITCH_MS = T_PRE_MS
T_END_MS = T_PRE_MS + T_POST_MS
EARLY_MS = 400.0
EDGE_CYCLE_MS = 400.0
N_DT, N_SURVEY, N_DENSE, N_FACT, N_SWITCH, N_PHASE, N_SENS, N_TOPUP = 200, 20, 100, 100, 40, 20, 40, 200
SEED_DT0, SEED_SURVEY0, SEED_DIAG0, SEED_BRANCH0 = 100000, 110000, 120000, 130000
SEED_ADAPT0, SEED_FACT0 = 135000, 140000
SEED_SHAM_TRAIN0, SEED_SHAM_TEST0 = 150000, 151000
SEED_SWITCH0, SEED_PHASE0, SEED_LONG0, SEED_TOPUP0 = 160000, 170000, 180000, 190000

TOL = {"p": 0.10, "freq_hz": 0.15, "C": 0.05, "phase_error_deg": 8.0, "width_ms": 15.0}
DT_POINTS = (
    (36.0, 36.0), (38.0, 38.0), (40.0, 40.0), (42.0, 42.0),
    (50.0, 190.0), (190.0, 50.0), (120.0, 120.0), (20.0, 20.0), (0.0, 0.0),
)
SURVEY_I = tuple(float(x) for x in range(0, 201, 20))
DIAG_J = tuple(float(x) for x in range(34, 47))
BRANCH_GAPS = (
    (70.0, 190.0), (80.0, 200.0), (85.0, 175.0), (95.0, 145.0), (105.0, 135.0),
    (45.0, 195.0), (55.0, 185.0), (160.0, 80.0), (175.0, 85.0), (200.0, 80.0),
    (70.0, 170.0), (90.0, 150.0), (150.0, 90.0), (170.0, 70.0),
)
NOISE_REL = 0.05
SIGMA_120 = (6.0, 6.0)
SIGMA_190_50 = (9.5, 2.5)
SIGMA_50_190 = (2.5, 9.5)

ATLAS_TYPES = (
    "inactive", "unilateral", "irregular", "high_overlap", "antiphase_peaks", "shifted_peaks",
)
N_JOBS_MAP = max(1, min(12, (os.cpu_count() or 8) - 8))
N_JOBS_FINE_DT = max(1, min(6, (os.cpu_count() or 8) - 12))

SUBDIRS = (
    "00_input_audit", "01_frozen_plan", "02_code", "03_tests", "04_numerics",
    "05_processed", "06_statistics", "07_figure_source_data",
    "08_figures_main/pdf", "08_figures_main/svg", "08_figures_main/png",
    "09_figures_supplement/pdf", "09_figures_supplement/svg", "09_figures_supplement/png",
    "10_manuscript", "11_reproducibility", "12_qa", "raw", "traces",
)


def n_jobs_for_dt(dt_ms: float, requested: int | None = None) -> int:
    cpu = os.cpu_count() or 8
    req = N_JOBS_MAP if requested is None else int(requested)
    if dt_ms <= 0.007:
        return max(1, min(req, N_JOBS_FINE_DT, max(1, cpu - 12)))
    return max(1, min(req, N_JOBS_MAP, max(1, cpu - 8)))


def rel_sigma(i_f: float, i_e: float) -> tuple[float, float]:
    return float(NOISE_REL * max(abs(i_f), 1.0)), float(NOISE_REL * max(abs(i_e), 1.0))


def JD_from_IE(i_f: float, i_e: float) -> tuple[float, float]:
    return round(0.5 * (i_f + i_e), 6), round(0.5 * (i_f - i_e), 6)
