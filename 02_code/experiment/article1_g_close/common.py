"""Frozen close-out constants. Working thresholds unchanged."""
from __future__ import annotations

import os
from pathlib import Path

from experiment.article1_muscle.common import *  # noqa: F401,F403
from experiment.article1_muscle.common import PROJECT_ROOT

PKG = PROJECT_ROOT / "article1_g_close_revision"
PLAN_PATH = Path(__file__).resolve().parent / "analysis_plan_g_close_frozen.md"
CURRENT = PKG / "CURRENT_RUN.txt"
MAP200_RUN = PROJECT_ROOT / "article1_map200_revision" / "20261007_234145_b6e22e42d245"

DT_MS_CAND = (0.025, 0.0125, 0.00625)
REC_SCORE_MS = 1.0
REC_SAVE_MS = 4.0
STATIC_MS = 10_000.0
SCORE_MS = 5_000.0
I_APPLY_MIN, I_APPLY_MAX = 0.0, 250.0
N_CONFIRM, N_CONV = 60, 12
PULSE_THR, PULSE_THR_LO, PULSE_THR_HI = 0.25, 0.20, 0.30
PRACTICAL = {"freq_hz": 0.15, "p": 0.10}

N_JOBS_MAP = max(1, min(12, (os.cpu_count() or 8) - 8))
N_JOBS_FINE_DT = max(1, min(6, (os.cpu_count() or 8) - 12))

SEED_CONFIRM0 = 90000
SEED_CONV0 = 90100

CONV_POINTS = (
    (50.0, 190.0),
    (190.0, 50.0),
    (120.0, 120.0),
    (200.0, 200.0),
    (36.0, 36.0),
    (40.0, 40.0),
)
CONV_REQUIRED = CONV_POINTS[:4]
CONTROLS = ((20.0, 20.0), (200.0, 200.0))
MAIN_PAIRS = (
    ((50.0, 190.0), (120.0, 120.0), "flex_heavy_vs_sym"),
    ((190.0, 50.0), (120.0, 120.0), "ext_heavy_vs_sym"),
)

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


def JD_from_IE(i_f: float, i_e: float) -> tuple[float, float]:
    return round(0.5 * (i_f + i_e), 6), round(0.5 * (i_f - i_e), 6)


def IE_from_JD(j: float, d: float) -> tuple[float, float] | None:
    i_f, i_e = round(j + d, 6), round(j - d, 6)
    if i_f < -1e-9 or i_e < -1e-9:
        return None
    return float(i_f), float(i_e)


def slice_points() -> list[tuple[float, float, float, float, str]]:
    """(i_flex, i_ext, J, D, family)"""
    out, seen = [], set()

    def add(j, d, fam):
        pair = IE_from_JD(j, d)
        if not pair:
            return
        key = (round(pair[0], 6), round(pair[1], 6))
        if key in seen:
            return
        seen.add(key)
        out.append((key[0], key[1], float(j), float(d), fam))

    for d in range(-80, 81, 10):
        add(120.0, float(d), "J120")
    for j in (100.0, 130.0):
        for d in (-70.0, -60.0, -50.0, 0.0, 50.0, 60.0, 70.0):
            add(j, d, f"J{int(j)}")
    add(20.0, 0.0, "control")
    add(200.0, 0.0, "control")
    return out
