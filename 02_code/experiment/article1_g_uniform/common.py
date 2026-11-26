"""TZ 20.10.2026 19:44: uniform G5 current map. Protocol locked to the 16.10.2026 release."""
from __future__ import annotations

import os
from pathlib import Path

from experiment.article1_g_final.common import *  # noqa: F401,F403
from experiment.article1_g_final.classify import FROZEN
from experiment.article1_muscle.common import PROJECT_ROOT

PKG = PROJECT_ROOT / "article1_g_uniform_revision"
PLAN_PATH = Path(__file__).resolve().parent / "analysis_plan_uniform_frozen.md"
CURRENT = PKG / "CURRENT_RUN.txt"

SRC_RUN = PROJECT_ROOT / "article1_g_closeout_revision" / "20261016_154317_b6e22e42d245"
SRC_ZIPS = (
    PROJECT_ROOT / "article1_g_closeout_revision" / "20261016_154317_b6e22e42d245_tables_code_figures.zip",
    PROJECT_ROOT / "article1_g_closeout_revision" / "20261016_154317_b6e22e42d245_traces_switch.zip",
    PROJECT_ROOT / "article1_g_closeout_revision" / "20261016_154317_b6e22e42d245_traces_map.zip",
    PROJECT_ROOT / "article1_g_closeout_revision" / "20261016_154317_b6e22e42d245_traces_fact.zip",
)
SRC_ZIP_SHA = {
    "20261016_154317_b6e22e42d245_tables_code_figures.zip":
        "3462a657a390ae20fc047eda2eab1da369191f65b4486fe3d2a7800950dcb9bb",
    "20261016_154317_b6e22e42d245_traces_switch.zip":
        "5efd5071be44fef3cc621e23acea1bcda222f0946a10b410be8065b2e7bf11ec",
    "20261016_154317_b6e22e42d245_traces_map.zip":
        "7d2afd7c166f0d8bb66788c9f624bbc876df75a9f493a01cb414678ebed326e1",
    "20261016_154317_b6e22e42d245_traces_fact.zip":
        "766fb9bcc80cd44abdb268fdbb2810ef1079f0cd27cf82af153d2dc0e0640237",
}
CODE_VERSION = "article1_g_uniform_20261020_1944"

DT_MS = 0.0125
DT_FINE_MS = 0.00625
N_SURVEY = 20
N_LOCAL = 100
N_DT_CONTROL = 20
N_DT_WORKING = 100
SEED_G5_NEW = 300000
SEED_L_NEW = 400000
SEED_2020_NEW = 410000
SEED_DT_NEW = 420000
G5_STEP = 5.0
G5_MAX = 200.0
L_LO, L_HI = 34, 42
PT_2020 = (20.0, 20.0)

# Frozen before any new map is inspected.
EXTRA100_RULE = {
    "class": "antiphase_peaks",
    "wilson_hi_min": 0.8,
    "sample": "survey_n20_predeclared_seeds",
    "neighbors": "G5_4adjacent_step5",
    "target_n": 100,
    "applies_outside_L": True,
    "does_not_replace_n20_everywhere": True,
}
WORKING_POINT_RULE = {
    "class": "antiphase_peaks",
    "wilson_lo_min": 0.8,
    "dt_status": "dt_pass",
    "does_not_change_atlas_labels": True,
}

# Spatially distributed dt control sample on G5, declared before the new map.
DT_CONTROL_G5 = tuple(
    (float(x), float(y))
    for x in (0, 80, 160, 200)
    for y in (0, 80, 160, 200)
) + (
    (20.0, 20.0), (40.0, 40.0), (100.0, 100.0),
    (40.0, 120.0), (120.0, 40.0), (100.0, 200.0), (200.0, 100.0),
)

JOB_KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode")

SUBDIRS = (
    "00_input_audit", "01_frozen_plan", "02_code", "03_tests", "04_numerics",
    "05_processed", "06_statistics", "07_figure_source_data", "figure_data",
    "08_figures_main/pdf", "08_figures_main/svg", "08_figures_main/png",
    "09_figures_supplement/pdf", "09_figures_supplement/svg", "09_figures_supplement/png",
    "10_manuscript", "11_reproducibility", "12_qa", "raw", "traces",
)


def g5_nodes() -> list[tuple[float, float]]:
    xs = [float(v) for v in range(0, int(G5_MAX) + 1, int(G5_STEP))]
    return [(a, b) for a in xs for b in xs]


def local_nodes() -> list[tuple[float, float]]:
    return [(float(a), float(b)) for a in range(L_LO, L_HI + 1) for b in range(L_LO, L_HI + 1)]


def on_g5(a: float, b: float) -> bool:
    return (abs(a / G5_STEP - round(a / G5_STEP)) < 1e-9
            and abs(b / G5_STEP - round(b / G5_STEP)) < 1e-9
            and -1e-9 <= a <= G5_MAX + 1e-9 and -1e-9 <= b <= G5_MAX + 1e-9)


def n_jobs_req(dt_ms: float, requested: int | None = None) -> int:
    return n_jobs_for_dt(dt_ms, 12 if requested is None else requested)
