"""Closeout constants. Plan frozen 14.10.2026 before new simulations."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from experiment.article1_g_final.common import *  # noqa: F401,F403
from experiment.article1_muscle.common import PROJECT_ROOT

PKG = PROJECT_ROOT / "article1_g_closeout_revision"
PLAN_PATH = Path(__file__).resolve().parent / "analysis_plan_frozen.md"
CURRENT = PKG / "CURRENT_RUN.txt"
# Immutable inputs for TZ 16.10.2026 15:32: the four 200254 ZIPs (do not overwrite NPZ).
SRC_RUN = PROJECT_ROOT / "article1_g_closeout_revision" / "20261015_200254_b6e22e42d245"
SRC_ZIPS = (
    PROJECT_ROOT / "article1_g_closeout_revision" / "20261015_200254_b6e22e42d245_tables_code_figures.zip",
    PROJECT_ROOT / "article1_g_closeout_revision" / "20261015_200254_b6e22e42d245_traces_switch.zip",
    PROJECT_ROOT / "article1_g_closeout_revision" / "20261015_200254_b6e22e42d245_traces_map.zip",
    PROJECT_ROOT / "article1_g_closeout_revision" / "20261015_200254_b6e22e42d245_traces_fact.zip",
)
SRC_ZIP_SHA = {
    "20261015_200254_b6e22e42d245_tables_code_figures.zip":
        "bfe2cd612cd91c0e626266275167f76f8fafdf05c0f9e93f5831118ed9e0c61b",
    "20261015_200254_b6e22e42d245_traces_switch.zip":
        "b46a6111a9c0549a0d6da44b5403cc4a0f5bb49f4aa111a7a7aa1f8d17752eac",
    "20261015_200254_b6e22e42d245_traces_map.zip":
        "19079851231bc1ff242a6f7dd962ca09e9b4dd347c2d3a5874d234b513b2749d",
    "20261015_200254_b6e22e42d245_traces_fact.zip":
        "cbf016f0074cc302fed5bb5f0ac8cf8b1659da1ff8e872999192f9e30f5ddf20",
}
CODE_VERSION = "article1_g_final_20261016_1532"
F02_DT_POINTS = (34.0, 35.0, 37.0, 43.0, 44.0, 45.0, 46.0)
SEED_DT_F02 = 240000
N_DT_F02 = 200
F05_PANELS = ("boundary_fwd", "fixsig_fwd", "onset_fwd", "sym_asym_ef_fwd")
F05_SHAM_C0_REGRESSION = {
    "boundary_fwd": 0.23737,
    "fixsig_fwd": 0.21228,
    "onset_fwd": 0.16563,
    "sym_asym_ef_fwd": 0.22672,
}
F05_FORBIDDEN_SHAM = "sham_120_120"
F05_FORBIDDEN_C0 = 0.26800
F02_UNCONFIRMED = (38.0, 39.0, 40.0, 41.0)
SEED_DT_FIX42 = 230000
N_DT_FIX42 = 200

EARLY_INCLUSIVE_MS = 400.0
EARLY_N_AT_1MS = 401
MIXED_P = 0.70
BOOT_N = 800
SEED_DT_FACT0 = 210000
SEED_FIXSIG0 = 200000
N_FIXSIG = 40
N_FIXSIG_SHAM = 40
SIGMA_FIX = (1.8, 1.8)
DT_FACT_LIMIT = 0.003125

FACT_DT_CELLS = (
    ("fact_dt_190_50_s66", 190.0, 50.0, 6.0, 6.0),
    ("fact_dt_120_120_s9525", 120.0, 120.0, 9.5, 2.5),
    ("fact_dt_50_190_s66", 50.0, 190.0, 6.0, 6.0),
    ("fact_dt_120_120_s2595", 120.0, 120.0, 2.5, 9.5),
)

SUBDIRS = (
    "00_input_audit", "01_frozen_plan", "02_code", "03_tests", "04_numerics",
    "05_processed", "06_statistics", "07_figure_source_data",
    "08_figures_main/pdf", "08_figures_main/svg", "08_figures_main/png",
    "08_figures_main/journal_widths",
    "09_figures_supplement/pdf", "09_figures_supplement/svg", "09_figures_supplement/png",
    "09_figures_supplement/journal_widths",
    "10_manuscript", "11_reproducibility", "12_qa", "raw", "traces", "figure_data",
)


def boot_seed(key: str) -> int:
    return int(hashlib.md5(str(key).encode("utf-8")).hexdigest()[:8], 16) % 10_000


def n_jobs_for_dt(dt_ms: float, requested: int | None = None) -> int:
    cpu = os.cpu_count() or 8
    req = N_JOBS_MAP if requested is None else int(requested)
    if dt_ms <= 0.007:
        return max(1, min(req, N_JOBS_FINE_DT, max(1, cpu - 12)))
    return max(1, min(req, N_JOBS_MAP, max(1, cpu - 8)))
