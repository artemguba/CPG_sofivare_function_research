"""Binary muscle_working only. CPG and joint labels are not produced."""
from __future__ import annotations

from typing import Any

import numpy as np

from experiment.article1_muscle.common import N_CYCLES_MIN_STATIC, THRESHOLDS

SENSITIVITY = {
    "plv": (0.60, 0.70, 0.80),
    "phase_error_deg": (20.0, 30.0, 40.0),
    "muscle_coactivation_max": (0.20, 0.25, 0.30),
    "n_cycles": (3, 5, 7),
}


def classify_muscle(metrics: dict[str, Any], thresholds: dict[str, float] | None = None, n_cycles_min: int | None = None) -> dict[str, Any]:
    thr = dict(THRESHOLDS)
    if thresholds:
        thr.update(thresholds)
    nmin = int(n_cycles_min if n_cycles_min is not None else thr.get("n_cycles", N_CYCLES_MIN_STATIC))
    reasons = []
    if not int(metrics.get("muscle_active_both", 0)):
        reasons.append("inactive")
    if not (np.isfinite(metrics.get("muscle_n_cycles", 0)) and metrics["muscle_n_cycles"] >= nmin):
        reasons.append("few_cycles")
    plv = metrics.get("muscle_plv", float("nan"))
    err = metrics.get("muscle_phase_error_180", float("nan"))
    cv = metrics.get("muscle_cv_isi", float("nan"))
    coact = metrics.get("muscle_coactivation", float("nan"))
    if not (np.isfinite(plv) and plv >= thr["plv"]):
        reasons.append("plv")
    if not (np.isfinite(err) and err <= thr["phase_error_deg"]):
        reasons.append("phase")
    if not (np.isfinite(coact) and coact <= thr["muscle_coactivation_max"]):
        reasons.append("coactivation")
    if np.isfinite(cv) and cv > thr["cv_isi"]:
        reasons.append("cv")
    return {
        **metrics,
        "muscle_working": int(len(reasons) == 0),
        "muscle_fail_reasons": ",".join(reasons),
        "phase_method_primary": "hilbert",
        "overlap_metric": "muscle_coactivation_only",
        "rule_plv": thr["plv"],
        "rule_phase_error_deg": thr["phase_error_deg"],
        "rule_muscle_coactivation_max": thr["muscle_coactivation_max"],
        "rule_n_cycles": nmin,
    }


def sensitivity_passes(metrics: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for plv in SENSITIVITY["plv"]:
        for err in SENSITIVITY["phase_error_deg"]:
            for co in SENSITIVITY["muscle_coactivation_max"]:
                for n_cyc in SENSITIVITY["n_cycles"]:
                    key = f"muscle_plv{plv:.2f}_err{err:.0f}_co{co:.2f}_cyc{n_cyc}"
                    classified = classify_muscle(
                        metrics,
                        {"plv": plv, "phase_error_deg": err, "muscle_coactivation_max": co, "n_cycles": n_cyc},
                        n_cycles_min=n_cyc,
                    )
                    out[key] = int(classified["muscle_working"])
    return out
