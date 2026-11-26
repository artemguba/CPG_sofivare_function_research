"""TZ G §4: synthetic 1:1 tests + current-map phase maps from existing table (no new grid sims)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g.common import MUSCLE_RUN, append_log, md_table, wilson_ci, write_json
from experiment.article1_g.phase import one_to_one
from experiment.article1_g.s00_setup import current_run
from experiment.article1_muscle.s03_synthetic_tests import burst


def synth_case(name: str, ff, fe, t, expect: dict) -> dict:
    o = one_to_one(t, ff, fe)
    ok = True
    detail = {}
    for k, (lo, hi) in expect.items():
        v = o[k]
        detail[k] = v
        if lo is None:
            ok &= not np.isfinite(v)
        else:
            ok &= np.isfinite(v) and lo <= float(v) <= hi
    return {"test": name, "pass": bool(ok), **{k: o[k] for k in ("share_1to1", "share_1to1_flexref", "n_flex_missed_ant", "n_flex_extra_ant", "n_flex_cycles")}, "expected": str(expect)}


def main() -> None:
    run = current_run()
    rng = np.random.default_rng(7)
    t = np.arange(1, 8001) * 1.0
    ff = burst(t, 5.0, 0) + rng.normal(0, 0.02, t.size)
    fe = burst(t, 5.0, 180) + rng.normal(0, 0.02, t.size)
    rows = [synth_case("anti_1to1", ff, fe, t, {"share_1to1_flexref": (0.85, 1.0), "n_flex_missed_ant": (0, 2), "n_flex_extra_ant": (0, 2)})]

    fe_miss = fe.copy()
    # zero one extensor burst (~200 ms around 4 s)
    fe_miss[(t >= 4000) & (t < 4200)] = 0.0
    rows.append(synth_case("missed_ext_peak", ff, fe_miss, t, {"n_flex_missed_ant": (1, 8)}))

    # Extra antagonist peaks must be ≥100 ms apart (frozen peak distance).
    fe_extra = burst(t, 10.0, 90) + rng.normal(0, 0.02, t.size)
    rows.append(synth_case("extra_ext_peak", ff, fe_extra, t, {"n_flex_extra_ant": (10, 80), "share_1to1_flexref": (0.0, 0.3)}))

    fe12 = burst(t, 10.0, 0) + rng.normal(0, 0.02, t.size)  # 2:1 ext:flex
    rows.append(synth_case("ratio_2to1_ext", ff, fe12, t, {"share_1to1_flexref": (0.0, 0.4), "n_flex_extra_ant": (10, 200)}))

    ff21 = burst(t, 10.0, 0) + rng.normal(0, 0.02, t.size)
    rows.append(synth_case("ratio_2to1_flex", ff21, fe, t, {"share_1to1": (0.0, 0.2), "n_flex_missed_ant": (20, 200)}))

    df = pd.DataFrame(rows)
    df.to_csv(run / "03_tests" / "phase_1to1_synthetic.csv", index=False)
    write_json(run / "03_tests" / "phase_1to1_synthetic.json", {"n": int(len(df)), "n_pass": int(df["pass"].sum()), "failed": df.loc[~df["pass"], "test"].tolist()})
    (run / "03_tests" / "phase_1to1_synthetic.md").write_text("# Синтетические тесты событийной фазы 1:1\n\n" + md_table(df.drop(columns=["expected"]), ".3g") + "\n", encoding="utf-8")
    append_log(run, f"s02: 1:1 synthetic {int(df['pass'].sum())}/{len(df)}; failed={df.loc[~df['pass'], 'test'].tolist()}")

    raw = pd.read_csv(MUSCLE_RUN / "raw" / "map_runs.csv")
    raw = raw[raw["grid"] == "main"] if "grid" in raw.columns else raw
    raw = raw.assign(phase_valid=raw["plv"].notna().astype(int), active_both=raw["active_both"].astype(int))
    rows = []
    for (i_f, i_e), g in raw.groupby(["i_flex", "i_ext"]):
        n = int(len(g))
        k_act = int(g["active_both"].sum())
        k_val = int(g["phase_valid"].sum())
        k_w = int(g["muscle_working"].sum())
        val = g[g["phase_valid"] == 1]
        lo_a, hi_a = wilson_ci(k_act, n)
        lo_v, hi_v = wilson_ci(k_val, n)
        lo_w, hi_w = wilson_ci(k_w, n)
        rows.append(
            {
                "i_flex": i_f, "i_ext": i_e, "n_runs": n,
                "k_active_both": k_act, "p_active_both": k_act / n, "p_act_ci_low": lo_a, "p_act_ci_high": hi_a,
                "k_valid_phase": k_val, "p_valid_phase": k_val / n, "p_val_ci_low": lo_v, "p_val_ci_high": hi_v,
                "p_invalid_phase": 1.0 - k_val / n,
                "k_working": k_w, "p_working": k_w / n, "p_w_ci_low": lo_w, "p_w_ci_high": hi_w,
                "plv_median_valid": float(val["plv"].median()) if len(val) else np.nan,
                "phase_deg_circmean_valid": float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(val["phase_deg"].to_numpy(float))))))) if len(val) else np.nan,
                "phase_error_median_valid": float(val["phase_error_deg"].median()) if len(val) else np.nan,
                "freq_median_active": float(g.loc[g["active_both"] == 1, "freq_hz"].median()) if k_act else np.nan,
            }
        )
    agg = pd.DataFrame(rows)
    agg.to_csv(run / "05_processed" / "current_map_phase_layers.csv", index=False)
    hi = agg[(agg["n_runs"] >= 12) & (agg["k_valid_phase"] >= 12) & (agg["phase_error_median_valid"] > 30) & (agg["plv_median_valid"] >= 0.70)].sort_values("plv_median_valid", ascending=False)
    write_json(run / "06_statistics" / "high_plv_wrong_phase_points.json", {"n": int(len(hi)), "top": hi.head(8).to_dict(orient="records")})
    append_log(run, f"s02: current-map layers {len(agg)} points; high-PLV wrong-phase candidates={len(hi)}")


if __name__ == "__main__":
    main()
