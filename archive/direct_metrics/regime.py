"""Transparent multi-criteria working-regime rule. M is never used here."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_direct.common import N_CYCLES_MIN, SUCCESS_HOLD_MS

DEFAULT_THRESHOLDS = {
    "plv": 0.70,
    "phase_error_deg": 30.0,
    "alternation": 0.75,
    "coactivation": 0.25,
    "cv_isi": 0.40,
    "n_cycles": N_CYCLES_MIN,
}

SENSITIVITY_GRID = {
    "plv": (0.60, 0.70, 0.80),
    "phase_error_deg": (20.0, 30.0, 40.0),
    "alternation": (0.65, 0.75, 0.85),
    "n_cycles": (3, 5, 7),
}


def _level_pass(metrics: dict[str, Any], prefix: str, thr: dict[str, float]) -> dict[str, Any]:
    plv = metrics.get(f"{prefix}_plv", float("nan"))
    err = metrics.get(f"{prefix}_phase_error_peaks_180", float("nan"))
    if not np.isfinite(err):
        err = metrics.get(f"{prefix}_phase_error_180", float("nan"))
    alt = metrics.get(f"{prefix}_alternation", float("nan"))
    coact = metrics.get(f"{prefix}_coactivation", float("nan"))
    cv = metrics.get(f"{prefix}_cv_isi", float("nan"))
    n_cycles = metrics.get(f"{prefix}_n_cycles", 0.0)
    active = int(metrics.get(f"{prefix}_active_both", 0))
    reasons = []
    if not active:
        reasons.append("inactive")
    if not (np.isfinite(n_cycles) and n_cycles >= thr["n_cycles"]):
        reasons.append("few_cycles")
    if not (np.isfinite(plv) and plv >= thr["plv"]):
        reasons.append("plv")
    if not (np.isfinite(err) and err <= thr["phase_error_deg"]):
        reasons.append("phase")
    if not (np.isfinite(alt) and alt >= thr["alternation"]):
        reasons.append("alternation")
    if np.isfinite(coact) and coact > thr["coactivation"]:
        reasons.append("coactivation")
    if np.isfinite(cv) and cv > thr["cv_isi"]:
        reasons.append("cv")
    ok = int(len(reasons) == 0)
    return {
        f"{prefix}_working": ok,
        f"{prefix}_fail_reasons": ",".join(reasons) if reasons else "",
        f"{prefix}_plv_used": plv if np.isfinite(plv) else float("nan"),
        f"{prefix}_phase_error_used": err if np.isfinite(err) else float("nan"),
    }


def classify_regime(
    metrics: dict[str, Any],
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    thr = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)
    cpg = _level_pass(metrics, "cpg", thr)
    mus = _level_pass(metrics, "muscle", thr)
    joint = int(cpg["cpg_working"] == 1 and mus["muscle_working"] == 1)
    agree = int(cpg["cpg_working"] == mus["muscle_working"])
    mismatch = "agree"
    if cpg["cpg_working"] and not mus["muscle_working"]:
        mismatch = "cpg_anti_muscle_not"
    elif mus["muscle_working"] and not cpg["cpg_working"]:
        mismatch = "muscle_anti_cpg_not"
    return {
        **metrics,
        **cpg,
        **mus,
        "joint_working": joint,
        "cpg_muscle_agree": agree,
        "mismatch_type": mismatch,
        "rule_plv": thr["plv"],
        "rule_phase_error_deg": thr["phase_error_deg"],
        "rule_alternation": thr["alternation"],
        "rule_n_cycles": thr["n_cycles"],
    }


def sensitivity_passes(metrics: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for plv in SENSITIVITY_GRID["plv"]:
        for err in SENSITIVITY_GRID["phase_error_deg"]:
            for alt in SENSITIVITY_GRID["alternation"]:
                for n_cyc in SENSITIVITY_GRID["n_cycles"]:
                    key = f"joint_plv{plv:.2f}_err{err:.0f}_alt{alt:.2f}_cyc{n_cyc}"
                    classified = classify_regime(
                        metrics,
                        {
                            "plv": plv,
                            "phase_error_deg": err,
                            "alternation": alt,
                            "n_cycles": n_cyc,
                        },
                    )
                    out[key] = int(classified["joint_working"])
    return out


def hold_time_ok(n_cycles: float, duration_ms: float, period_ms: float) -> int:
    three_cycles_ms = 3.0 * period_ms if np.isfinite(period_ms) and period_ms > 0 else float("inf")
    needed = min(max(SUCCESS_HOLD_MS, three_cycles_ms if np.isfinite(three_cycles_ms) else SUCCESS_HOLD_MS), duration_ms)
    return int(duration_ms >= needed and n_cycles >= 3)
