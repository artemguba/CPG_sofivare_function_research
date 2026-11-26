"""2x2 current × noise. Shared baseline is one sample, not two. Effects = mean differences."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import ATLAS_TYPES, SRC_RUN, append_log, write_json
from experiment.article1_g_closeout.paths import rel_trace, run_id_row
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.scoring import plv_flag
from experiment.article1_g_closeout.stats import agg_cells, mean_diff_ci, mean_ci, bootstrap_median_ci, boot_seed
from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_muscle.common import newcombe_diff_ci, wilson_ci

BRANCH = {
    "fe": {"I_old": (120.0, 120.0), "I_new": (190.0, 50.0), "S_old": (6.0, 6.0), "S_new": (9.5, 2.5),
           "stages": {"Iold_Sold": "fact_fe_Iold_Sold", "Inew_Sold": "fact_fe_Inew_Sold",
                      "Iold_Snew": "fact_fe_Iold_Snew", "Inew_Snew": "fact_fe_Inew_Snew"}},
    "ef": {"I_old": (120.0, 120.0), "I_new": (50.0, 190.0), "S_old": (6.0, 6.0), "S_new": (2.5, 9.5),
           "stages": {"Iold_Sold": "fact_ef_Iold_Sold", "Inew_Sold": "fact_ef_Inew_Sold",
                      "Iold_Snew": "fact_ef_Iold_Snew", "Inew_Snew": "fact_ef_Inew_Snew"}},
}
METRICS = (("freq_hz", "freq"), ("C", "C"), ("phase_error_peaks_deg", "peak_err"),
           ("pulse_width_flex_ms", "wflex"), ("pulse_width_ext_ms", "wext"))


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = reclassify_frame(df)
    rows = []
    for rec in df.to_dict("records"):
        rec.update(plv_flag(rec))
        rec["trace"] = rel_trace(rec.get("trace", ""))
        rec["run_id"] = run_id_row(rec.get("stage", "fact"), rec.get("i_flex"), rec.get("i_ext"),
                                   rec.get("noise_seed", 0), rec.get("dt_ms", 0.0125), rec.get("noise_mode", "absolute"))
        rec["J_F"], rec["J_E"] = rec.get("i_flex"), rec.get("i_ext")
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    run = current_run()
    raw = pd.read_csv(SRC_RUN / "05_processed" / "factorial_runs.csv", low_memory=False)
    df = _prep(raw)
    df.to_csv(run / "05_processed" / "factorial_runs.csv", index=False)
    # shared baseline: Iold_Sold of both branches are the same 100 seeds
    fe_base = df[df.stage == "fact_fe_Iold_Sold"]
    ef_base = df[df.stage == "fact_ef_Iold_Sold"]
    shared = False
    if len(fe_base) and len(ef_base):
        s1 = set(fe_base.noise_seed.astype(int))
        s2 = set(ef_base.noise_seed.astype(int))
        shared = s1 == s2
    write_json(run / "06_statistics" / "factorial_shared_baseline.json", {
        "shared": shared, "n_fe_base": int(len(fe_base)), "n_ef_base": int(len(ef_base)),
        "note": "one sample of 100 runs at (120,120) sigma=(6,6), not two independent samples",
    })
    cells = []
    effects = []
    for br, spec in BRANCH.items():
        gmap = {cond: df[df.stage == st] for cond, st in spec["stages"].items()}
        for cond, g in gmap.items():
            if not len(g):
                continue
            rec = agg_cells(g.assign(condition=cond), extra_keys=("stage",)).iloc[0].to_dict()
            rec["branch"] = br
            rec["condition"] = cond
            rec["shared_baseline"] = int(cond == "Iold_Sold" and shared)
            rec["sigma_flex"] = float(g.noise_sigma_flex.iloc[0])
            rec["sigma_ext"] = float(g.noise_sigma_ext.iloc[0])
            rec["contrast_definition"] = "cell summaries: median bootstrap 95% CI and mean 95% CI"
            cells.append(rec)
        # effects: difference of MEANS
        def eff(a, b, label):
            out = []
            if a is None or b is None or not len(a) or not len(b):
                return out
            for col, name in METRICS:
                d, lo, hi = mean_diff_ci(a[col], b[col])
                out.append({"branch": br, "contrast": label, "metric": name, "estimator": "difference_of_means",
                            "diff": d, "lo": lo, "hi": hi, "n_a": int(len(a)), "n_b": int(len(b)),
                            "multiplicity": "descriptive_unadjusted_95CI",
                            "note": "not a difference of medians"})
            return out
        effects += eff(gmap.get("Inew_Sold"), gmap.get("Iold_Sold"), "ΔI|Sold  (Inew-Iold at Sold)")
        effects += eff(gmap.get("Inew_Snew"), gmap.get("Iold_Snew"), "ΔI|Snew  (Inew-Iold at Snew)")
        effects += eff(gmap.get("Iold_Snew"), gmap.get("Iold_Sold"), "ΔS|Iold  (Snew-Sold at Iold)")
        effects += eff(gmap.get("Inew_Snew"), gmap.get("Inew_Sold"), "ΔS|Inew  (Snew-Sold at Inew)")
        # interaction of means: (Inew_Snew - Iold_Snew) - (Inew_Sold - Iold_Sold)
        for col, name in METRICS:
            d1, lo1, hi1 = mean_diff_ci(gmap["Inew_Snew"][col], gmap["Iold_Snew"][col]) if len(gmap.get("Inew_Snew", [])) and len(gmap.get("Iold_Snew", [])) else (np.nan, np.nan, np.nan)
            d0, lo0, hi0 = mean_diff_ci(gmap["Inew_Sold"][col], gmap["Iold_Sold"][col]) if len(gmap.get("Inew_Sold", [])) and len(gmap.get("Iold_Sold", [])) else (np.nan, np.nan, np.nan)
            inter = d1 - d0 if np.isfinite(d1) and np.isfinite(d0) else np.nan
            se = np.sqrt(((hi1 - lo1) / 3.92) ** 2 + ((hi0 - lo0) / 3.92) ** 2) if np.isfinite(inter) else np.nan
            effects.append({"branch": br, "contrast": "interaction (ΔI|Snew - ΔI|Sold)", "metric": name,
                            "estimator": "difference_of_mean_differences", "diff": inter,
                            "lo": inter - 1.96 * se if np.isfinite(se) else np.nan,
                            "hi": inter + 1.96 * se if np.isfinite(se) else np.nan,
                            "n_a": int(len(gmap.get("Inew_Snew", []))), "n_b": int(len(gmap.get("Iold_Sold", []))),
                            "multiplicity": "descriptive_unadjusted_95CI",
                            "note": "not a difference of medians"})
    pd.DataFrame(cells).to_csv(run / "05_processed" / "factorial_cells.csv", index=False)
    pd.DataFrame(effects).to_csv(run / "06_statistics" / "factorial_effects.csv", index=False)
    ctrl = df[df.stage.astype(str).isin(("sens_off", "sens_abs005"))]
    if len(ctrl):
        agg_cells(ctrl, extra_keys=("stage",)).to_csv(run / "06_statistics" / "factorial_noise_controls.csv", index=False)
    append_log(run, f"s04: cells={len(cells)} shared_baseline={shared}")


if __name__ == "__main__":
    main()
