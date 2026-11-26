"""Fixed-σ 36↔42: do not upgrade a failed dt class-share check via Holm p-values."""
from __future__ import annotations

import json
import shutil

import pandas as pd

from experiment.article1_g_closeout.common import append_log, write_json
from experiment.article1_g_closeout.s00_setup import current_run


def main() -> dict:
    run = current_run()
    dt = {}
    p = run / "04_numerics" / "dt_fixsig42.json"
    if p.exists():
        dt = json.loads(p.read_text(encoding="utf-8"))
    prod = dt.get("production_0.0125_vs_0.00625") or {}
    finer = dt.get("finer_0.00625_vs_0.003125") or {}
    reason = (
        "Endpoint (42,42) at σ=(1.8,1.8): 0.0125 vs 0.00625 and 0.00625 vs 0.003125 both fail "
        "class-share TOL while continuous metrics pass. Holm p-values of the early_C contrast "
        "do not replace the dt check. The article may report 36↔42 as an observed early contrast "
        "at fixed σ, with current_only_numerically_confirmed=false. A numerically confirmed "
        "current-only claim would require a prospective validation_plan.json and new runs; "
        "that plan was written but not executed in this release."
    )
    write_json(run / "04_numerics" / "validation_plan.json", {
        "executed": False,
        "reason": "Strong current-only claim is not the article outcome; failed class-share dt stands.",
        "would_require": {
            "stationary": ["(36,36)", "(42,42)"],
            "switches": ["36→42", "42→36"],
            "shams": ["sham 36", "sham 42"],
            "sigma": [1.8, 1.8],
            "early_window": "inclusive 0-400 ms = 401 samples at 1 ms",
            "dt_pairs": ["0.0125 vs 0.00625", "and finer only if production pair fails"],
            "stop": "do not raise n after seeing results to chase PASS",
        },
    })
    write_json(run / "04_numerics" / "claim_gate.json", {
        "claim_allowed": False,
        "current_only_numerically_confirmed": False,
        "reason": reason,
        "production_dt": prod,
        "finer_dt": finer,
        "holm_does_not_override_dt": True,
    })
    src = run / "04_numerics" / "dt_fixsig42.csv"
    out = run / "04_numerics" / "dt_fixsig_validation.csv"
    if src.exists():
        shutil.copy2(src, out)
    else:
        pd.DataFrame([{
            "i_flex": 42, "i_ext": 42, "noise_mode": "absolute", "sigma_flex": 1.8, "sigma_ext": 1.8,
            "dt_pair": "0.0125_vs_0.00625", "overall": prod.get("overall", "fail"),
            "continuous_status": prod.get("continuous_status"),
            "class_share_status": prod.get("class_share_status"),
            "current_only_numerically_confirmed": False,
        }]).to_csv(out, index=False)
    holm = run / "06_statistics" / "switch_early_contrasts.csv"
    if holm.exists():
        c = pd.read_csv(holm)
        if "holm_family" in c.columns:
            sub = c[c.holm_family.astype(str) == "current_only_fixed_sigma"]
        else:
            sub = c.iloc[0:0]
        sub.to_csv(run / "04_numerics" / "switch_dt_effects.csv", index=False)
    append_log(run, "s12: claim_allowed=false current_only_numerically_confirmed=false")
    return {"claim_allowed": False}


if __name__ == "__main__":
    main()
