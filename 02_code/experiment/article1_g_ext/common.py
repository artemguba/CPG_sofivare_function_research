"""Article G extended current map. Muscle thresholds stay frozen."""
from __future__ import annotations

from experiment.article1_muscle.common import *  # noqa: F401,F403
from experiment.article1_muscle.common import PROJECT_ROOT
from pathlib import Path

EXT_PACKAGE = PROJECT_ROOT / "article1_g_ext_revision"
EXT_PLAN_PATH = Path(__file__).resolve().parent / "analysis_plan_g_ext_frozen.md"
EXT_CURRENT = EXT_PACKAGE / "CURRENT_RUN.txt"
MUSCLE_RUN = PROJECT_ROOT / "article1_muscle_revision" / "20261005_222327_b6e22e42d245"

DT_MS = 0.025
REC_SCORE_MS = 1.0
REC_SAVE_MS = 4.0
STATIC_MS = 10_000.0
SCORE_MS = 5_000.0

SURVEY_STEP = 4.0
SURVEY_MAX = 40.0
STUDY_MAX = 60.0
# Driver clip for this TZ: non-negative currents with headroom above 60.
# Default muscle-article clip remains [0, 20] (5 Oct protocol domain).
I_APPLY_MIN = 0.0
I_APPLY_MAX = 80.0
EXTEND_MAX_LOOPS = 40
N_SURVEY = 12
N_CONFIRM = 60
SEED0 = {
    "archive": 51000,
    "survey": 80000,
    "confirm": 81000,
    "long": 82000,
    "dt": 83000,
    "dt_reconfirm": 84000,
}
REPRO_POINTS = ((8.0, 8.0), (10.0, 10.0), (8.0, 12.0), (14.0, 14.0), (20.0, 20.0))
J_LIST = (6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0)
DI_START = tuple(range(-12, 13, 2))
J_FINE = tuple(round(x, 1) for x in [5.0 + 0.5 * i for i in range(9)])

REPRO_STOP = {"freq_hz": 0.01, "plv": 0.005, "phase_error_deg": 1.0, "amp_flex": 0.05}

EXT_SUBDIRS = (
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


def currents_from_jd(j: float, di: float) -> tuple[float, float] | None:
    i_f = round(j + 0.5 * di, 6)
    i_e = round(j - 0.5 * di, 6)
    if i_f < -1e-9 or i_e < -1e-9:
        return None
    if i_f > STUDY_MAX + 1e-9 or i_e > STUDY_MAX + 1e-9:
        return None
    return float(i_f), float(i_e)


def jd_from_currents(i_f: float, i_e: float) -> tuple[float, float]:
    return round(0.5 * (i_f + i_e), 6), round(i_f - i_e, 6)
