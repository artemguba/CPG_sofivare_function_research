"""Reprocess 7520 map realizations from the immutable source tables+traces."""
from __future__ import annotations

import pandas as pd

from experiment.article1_g_closeout.common import ATLAS_TYPES, SRC_RUN, append_log, write_json
from experiment.article1_g_closeout.paths import rel_trace, run_id_row
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.scoring import plv_flag, rest_na
from experiment.article1_g_closeout.stats import agg_cells, sensitivity_shares
from experiment.article1_g_final.classify import reclassify_frame


def main() -> None:
    run = current_run()
    src = pd.read_csv(SRC_RUN / "05_processed" / "map_runs.csv", low_memory=False)
    src["atlas_type_old"] = src["atlas_type"] if "atlas_type" in src.columns else ""
    df = reclassify_frame(src)
    extra = []
    for rec in df.to_dict("records"):
        rec.update(plv_flag(rec))
        rec = rest_na(rec)
        rec["trace"] = rel_trace(rec.get("trace", ""))
        rec["J_F"] = rec.get("i_flex")
        rec["J_E"] = rec.get("i_ext")
        rec["run_id"] = run_id_row(rec.get("stage", "map"), rec["J_F"], rec["J_E"],
                                   rec.get("noise_seed", 0), rec.get("dt_ms", 0.0125),
                                   rec.get("noise_mode", "relative"))
        extra.append(rec)
    df = pd.DataFrame(extra)
    keep = [
        "run_id", "stage", "J_F", "J_E", "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode",
        "noise_sigma_flex", "noise_sigma_ext", "trace", "amp_flex", "amp_ext", "n_cycles",
        "freq_hz", "freq_flex_hz", "freq_ext_hz", "C", "phase_deg", "phase_error_peaks_deg",
        "pulse_width_flex_ms", "pulse_width_ext_ms", "duty_flex_pulse", "duty_ext_pulse",
        "cv", "share_1to1", "window_dfreq_hz", "plv", "plv_usable", "plv_suitable",
        "plv_unusable_reason", "hilbert_suitable", "atlas_type", "atlas_reason",
        "atlas_type_old", "metric_status_freq", "metric_status_C", "metric_status_phase",
    ]
    cols = [c for c in keep if c in df.columns]
    out = df[cols]
    out.to_csv(run / "05_processed" / "map_runs.csv", index=False)
    cells = agg_cells(df)
    cells.to_csv(run / "05_processed" / "map_cells.csv", index=False)
    trans = df.groupby(["atlas_type_old", "atlas_type"]).size().reset_index(name="n_runs")
    trans["share"] = trans["n_runs"] / trans["n_runs"].sum()
    trans.to_csv(run / "06_statistics" / "class_transition.csv", index=False)
    # modal transition by cell
    old_mode = src.groupby(["i_flex", "i_ext"])["atlas_type"].agg(lambda s: s.value_counts().idxmax()).reset_index(name="mode_old")
    new_mode = cells[["i_flex", "i_ext", "mode_type"]].rename(columns={"mode_type": "mode_new"})
    modal = old_mode.merge(new_mode, on=["i_flex", "i_ext"])
    modal_t = modal.groupby(["mode_old", "mode_new"]).size().reset_index(name="n_cells")
    modal_t.to_csv(run / "06_statistics" / "class_transition_modal.csv", index=False)
    sensitivity_shares(df).to_csv(run / "06_statistics" / "threshold_sensitivity.csv", index=False)
    n_inact = int((cells["mode_type"] == "inactive").sum())
    n_uni = int((cells["mode_type"] == "unilateral").sum())
    mixed = cells[cells["mixed"] == 1][["i_flex", "i_ext", "mode_type", "p_mode", "n_runs"]]
    mixed.to_csv(run / "06_statistics" / "mixed_cells.csv", index=False)
    write_json(run / "06_statistics" / "map_qa.json", {
        "n_runs": int(len(out)), "n_cells": int(len(cells)),
        "n_modal_inactive": n_inact, "n_modal_unilateral": n_uni,
        "n_mixed": int(len(mixed)),
        "p_sum_ok": bool((cells["p_sum"] - 1.0).abs().max() < 1e-9) if len(cells) else False,
        "runs_match_cells": bool(int(cells["n_runs"].sum()) == len(out)),
        "accept_232_7520": bool(len(cells) == 232 and len(out) == 7520),
        "only_00_rest": bool(n_inact == 1 and n_uni == 21),
    })
    append_log(run, f"s02: map runs={len(out)} cells={len(cells)} inactive={n_inact} unilateral={n_uni}")


if __name__ == "__main__":
    main()
