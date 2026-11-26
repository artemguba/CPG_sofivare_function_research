"""Confirmatory seeds and locked controller choices. Do not edit after launch."""
from __future__ import annotations

# Locked 2026-08-30 before confirmatory jobs. Do not reuse development seeds.
CONFIRMATORY_HYSTERESIS_SEEDS = list(range(2000, 2060))
EXPLORATORY_HYSTERESIS_SEEDS = list(range(0, 100))

TRANSITION_SEEDS = list(range(3000, 3040))

INTERVENTION_DEV_SEEDS = list(range(4000, 4020))
INTERVENTION_CONF_SEEDS = list(range(5000, 5040))

WINDOW_OOD_SEEDS = list(range(6000, 6010))
LONG_RUN_SEEDS = [11, 12, 13]

HYSTERESIS_I1 = (3.0, 7.5, 14.0, 19.0)
TRANSITION_LEVELS = (10.0, 12.0, 14.0, 16.0, 19.0)
INTERVENTION_TARGETS = (12.0, 14.0, 16.0, 19.0)

# Exploratory 400-seed dense staircase, locked before confirmatory interventions.
# 12 pA: up > down; 14/16/19 pA: down > up.
FAVORABLE_APPROACH = {
    12.0: "from_below",
    14.0: "from_above",
    16.0: "from_above",
    19.0: "from_above",
}

PRIMARY_M_TH = 0.70
I_HIGH = 90.0
I_ABOVE = 25.0
MAX_PRECONDITION_MS = 12_000.0
POST_OBSERVE_MS = 10_000.0
SUCCESS_HOLD_MS = 500.0
RAMP_MS = 2_000.0
RESET_HOLD_MS = 2_000.0
CLOSED_LOOP_NUDGE_PA = 2.0
CLOSED_LOOP_NUDGE_MS = 200.0
M_DYN_WINDOW_MS = 1_000.0
PRECONDITION_RANGE_MAX = 0.10
PRECONDITION_TREND_MAX = 0.10
PRECONDITION_FREQ_MIN_HZ = 0.30
PRECONDITION_FREQ_REL_MAX = 0.25
