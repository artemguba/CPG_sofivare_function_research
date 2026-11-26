"""Re-score 7520 map NPZ with the frozen 13.10.2026 18:24 classifier. NPZ files are not rewritten."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import append_log, write_json
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.stats import agg_cells
from experiment.article1_g_final.classify import FROZEN

CLASSIFIER = {
    "module": "experiment.article1_g_final.classify",
    "function": "atlas_type",
    "frozen": "2026-10-13 18:24",
    "features": "experiment.article1_g_final.scoring.score_static_rec",
    "thresholds": FROZEN,
    "note": "window_drift uses window_dfreq_hz; missing feature must not skip the frozen rule.",
}
WATCH_CELLS = ((20.0, 150.0), (20.0, 180.0), (140.0, 20.0), (150.0, 20.0), (20.0, 170.0), (39.0, 39.0))
FEAT = (
    "window_dfreq_hz", "C", "n_cycles", "cv", "share_1to1", "amp_flex", "amp_ext",
    "freq_flex_hz", "freq_ext_hz", "phase_error_peaks_deg", "atlas_reason",
)


def _one(payload: tuple) -> dict:
    run_s, rec = payload
    from experiment.article1_g_closeout.paths import load_npz
    from experiment.article1_g_final.scoring import score_static_rec
    old = rec.get("atlas_type")
    z = load_npz(Path(run_s), rec.get("trace", ""))
    if z is None:
        return {
            "run_id": rec.get("run_id"), "trace": rec.get("trace"),
            "old_label": old, "rescore_label": None, "final_label": None,
            "discrepancy_reason": "missing_npz", "decision": "UNRESOLVED",
            "i_flex": rec.get("i_flex"), "i_ext": rec.get("i_ext"),
            **{k: rec.get(k) for k in FEAT},
        }
    sc = score_static_rec(z)
    new = sc.get("atlas_type")
    old_drift = rec.get("window_dfreq_hz")
    try:
        old_drift_f = float(old_drift)
    except (TypeError, ValueError):
        old_drift_f = np.nan
    if str(old) == str(new):
        reason, decision, final = "agree", "keep", new
    elif (not np.isfinite(old_drift_f)) and sc.get("atlas_reason") == "window_drift":
        reason = ("release_table_missing_window_dfreq_hz; frozen classifier applies window_drift; "
                  "table corrected to rescore_label")
        decision, final = "correct_table", new
    else:
        reason = (f"disagree old={old} new={new} reason={sc.get('atlas_reason')}; "
                  "frozen NPZ features are authoritative")
        decision, final = "correct_table", new
    out = {
        "run_id": rec.get("run_id"), "trace": rec.get("trace"),
        "old_label": old, "rescore_label": new, "final_label": final,
        "discrepancy_reason": reason, "decision": decision,
        "i_flex": rec.get("i_flex"), "i_ext": rec.get("i_ext"),
        "scored": sc,
    }
    for k in FEAT:
        out[k] = sc.get(k)
    return out


def merge_dt_choice_json(run: Path) -> dict:
    """dt_choice.json must include the F02 seven-point production pair, not only dt_choice.csv."""
    chp = run / "04_numerics" / "dt_choice.csv"
    stp = run / "04_numerics" / "dt_f02_status.csv"
    ch = pd.read_csv(chp) if chp.exists() else pd.DataFrame()
    st = pd.read_csv(stp) if stp.exists() else pd.DataFrame()
    excl = []
    if len(ch):
        bad = ch[(ch["overall"] != "pass") & (ch["overall"] != "pass_rest")]
        if len(bad):
            cols = [c for c in ("i_flex", "i_ext", "noise_mode", "overall", "class_share_status",
                                "continuous_status") if c in bad.columns]
            excl = bad[cols].to_dict("records")
    f02 = []
    if len(st):
        f02 = json.loads(st.to_json(orient="records"))
    passed = [r for r in f02 if str(r.get("overall", "")).lower() == "pass"]
    failed = [r for r in f02 if str(r.get("overall", "")).lower() != "pass"]
    out = {
        "dt_main_ms": 0.0125,
        "rule": "entire 95% CI of difference inside TOL; continuous and class shares reported separately",
        "n_per_cell": 200,
        "excluded": excl,
        "f02_seven_points": f02,
        "f02_passed_J": [float(r["i_flex"]) for r in passed],
        "f02_failed_J": [float(r["i_flex"]) for r in failed],
        "f02_note": ("Of the seven new production-pair points, J=34,35,44,45 passed; "
                     "J=37,43,46 failed on class shares. J=38–41 are not a confirmed boundary."),
        "boundary_38_41": "not_confirmed",
        "claim_allowed_current_only": False,
    }
    write_json(run / "06_statistics" / "dt_choice.json", out)
    write_json(run / "04_numerics" / "dt_choice.json", out)
    return out


def main(n_jobs: int = 12) -> dict:
    run = current_run()
    mp = pd.read_csv(run / "05_processed" / "map_runs.csv", low_memory=False)
    old_cells = pd.read_csv(run / "05_processed" / "map_cells.csv") if (run / "05_processed" / "map_cells.csv").exists() else pd.DataFrame()
    slim = []
    for rec in mp.to_dict("records"):
        slim.append({
            "run_id": rec.get("run_id"), "trace": rec.get("trace"),
            "atlas_type": rec.get("atlas_type"), "window_dfreq_hz": rec.get("window_dfreq_hz"),
            "i_flex": rec.get("i_flex"), "i_ext": rec.get("i_ext"),
        })
    jobs = [(str(run), rec) for rec in slim]
    rows = [None] * len(jobs)
    write_json(run / "06_statistics" / "classifier_frozen.json", CLASSIFIER)
    print(f"s13: scoring {len(jobs)} map NPZ n_jobs={n_jobs}", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, n_jobs)) as ex:
        futs = {ex.submit(_one, j): i for i, j in enumerate(jobs)}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            rows[i] = fut.result()
            done += 1
            if done % 500 == 0 or done == len(jobs):
                print(f"s13: {done}/{len(jobs)}", flush=True)
    recon = pd.DataFrame(rows)
    n_unresolved = int((recon.decision == "UNRESOLVED").sum())
    n_disagree = int((recon.old_label.astype(str) != recon.rescore_label.astype(str)).sum())
    n_correct = int((recon.decision == "correct_table").sum())
    recon_out = recon.drop(columns=["scored"], errors="ignore")
    if "trace" in recon_out.columns:
        recon_out = recon_out.rename(columns={"trace": "npz_path"})
    recon_out.to_csv(run / "06_statistics" / "class_reconciliation.csv", index=False)

    # apply final labels and NPZ features into map_runs
    sc_rows = []
    for rec, r in zip(mp.to_dict("records"), rows):
        sc = r.get("scored") or {}
        merged = dict(rec)
        for k, v in sc.items():
            if k in ("atlas_type", "atlas_reason") or v is None:
                continue
            merged[k] = v
        merged["atlas_type_old"] = rec.get("atlas_type")
        merged["atlas_type"] = r["final_label"]
        merged["atlas_reason"] = sc.get("atlas_reason", rec.get("atlas_reason"))
        merged["window_dfreq_hz"] = sc.get("window_dfreq_hz", rec.get("window_dfreq_hz"))
        try:
            wdf = float(merged["window_dfreq_hz"])
        except (TypeError, ValueError):
            wdf = float("nan")
        if not np.isfinite(wdf) and str(merged.get("atlas_type")) == "inactive":
            merged["window_dfreq_note"] = "N/A_inactive_rest"
        else:
            merged["window_dfreq_note"] = ""
        sc_rows.append(merged)
    df = pd.DataFrame(sc_rows)
    df.to_csv(run / "05_processed" / "map_runs.csv", index=False)
    cells = agg_cells(df)
    cells.to_csv(run / "05_processed" / "map_cells.csv", index=False)

    watch = []
    for a, b in WATCH_CELLS:
        rec = {"i_flex": a, "i_ext": b}
        if len(old_cells):
            oh = old_cells[np.isclose(old_cells.i_flex, a) & np.isclose(old_cells.i_ext, b)]
            if len(oh):
                rec["old_mode_type"] = oh.iloc[0].get("mode_type")
                rec["old_p_mode"] = oh.iloc[0].get("p_mode")
        h = cells[np.isclose(cells.i_flex, a) & np.isclose(cells.i_ext, b)]
        if len(h):
            rec.update({c: h.iloc[0].get(c) for c in
                        ("mode_type", "p_mode", "mixed", "n_runs") if c in h.columns})
            rec["new_mode_type"] = rec.get("mode_type")
        rec["changed"] = str(rec.get("old_mode_type")) != str(rec.get("new_mode_type"))
        watch.append(rec)
    merge_dt_choice_json(run)
    write_json(run / "06_statistics" / "watched_cells.json", {"cells": watch})
    mixed = cells[cells["mixed"] == 1][["i_flex", "i_ext", "mode_type", "p_mode", "n_runs"]] if "mixed" in cells.columns else cells.iloc[0:0]
    mixed.to_csv(run / "06_statistics" / "mixed_cells.csv", index=False)
    n_inact = int((cells.mode_type == "inactive").sum()) if len(cells) else 0
    n_uni = int((cells.mode_type == "unilateral").sum()) if len(cells) else 0
    write_json(run / "06_statistics" / "map_qa.json", {
        "n_runs": int(len(df)), "n_cells": int(len(cells)),
        "n_modal_inactive": n_inact, "n_modal_unilateral": n_uni,
        "n_mixed": int(len(mixed)),
        "n_label_disagree": n_disagree, "n_table_corrected": n_correct,
        "n_unresolved": n_unresolved,
        "runs_match_cells": bool(int(cells.n_runs.sum()) == len(df)) if "n_runs" in cells.columns else False,
        "accept_232_7520": bool(len(cells) == 232 and len(df) == 7520),
        "classifier": CLASSIFIER,
        "wording": "7520 trajectories in 232 measured points; seeds are reused across some conditions",
    })
    summary = {"n": len(recon), "n_disagree": n_disagree, "n_unresolved": n_unresolved,
               "n_table_corrected": n_correct, "n_inactive": n_inact, "n_unilateral": n_uni}
    write_json(run / "06_statistics" / "class_reconciliation_summary.json", summary)
    append_log(run, f"s13: disagree={n_disagree} unresolved={n_unresolved} inactive={n_inact} unilateral={n_uni}")
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    main(12)
