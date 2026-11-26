"""Article G helpers. Muscle thresholds stay frozen in article1_muscle.common."""
from __future__ import annotations

from experiment.article1_muscle.common import *  # noqa: F401,F403
from experiment.article1_muscle.common import PACKAGE_ROOT, PLAN_PATH, PROJECT_ROOT
from pathlib import Path

G_PACKAGE = PROJECT_ROOT / "article1_g_revision"
G_PLAN_PATH = Path(__file__).resolve().parent / "analysis_plan_g_frozen.md"
G_CURRENT = G_PACKAGE / "CURRENT_RUN.txt"
MUSCLE_RUN = PROJECT_ROOT / "article1_muscle_revision" / "20261005_222327_b6e22e42d245"

CPG_N_FLEX = 1
CPG_N_EXT = 7
# Magnitudes 0.8 and 0.6 as in TZ; sign is inhibitory (M<0 → W stored negative).
# s=1 must reproduce the original fixed model, where W[7,1]=-0.8 and W[1,7]=-0.6.
W_FLEX_TO_EXT = -0.8  # W[7, 1], Flex → Ext
W_EXT_TO_FLEX = -0.6  # W[1, 7], Ext → Flex
S_COARSE = tuple(round(x, 2) for x in [i * 0.25 for i in range(0, 11)])  # 0 .. 2.5
S_REFINE_STEP = 0.05
I_HIST = (14.0, 14.0)
I_IN = (17.0, 15.0)
I_OUT = (4.0, 4.0)
I_BOUNDARY = (14.0, 15.0)
I_HIGHPLV = (10.0, 16.0)
Q_MIN = 0.20
Q_MAX = 3.141592653589793 - 0.20
REC_TRACE_MS = 4.0  # 250 Hz
PRACTICAL_S = 0.25
SEED0 = {
    "tests": 70000,
    "map": 71000,
    "refine": 72000,
    "trans": 73000,
    "hyst": 74000,
    "hold": 75000,
    "dt": 76000,
    "fb": 77000,
    "traces": 78000,
}

G_SUBDIRS = (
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
