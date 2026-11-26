"""results_section.md, claims_evidence.csv, dropped claims."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_final.common import append_log, write_json


def _fmt(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "NA"
    return "NA" if not np.isfinite(v) else f"{v:.{nd}f}"


def main() -> None:
    run = current_run()
    cells = pd.read_csv(run / "05_processed" / "map_cells.csv") if (run / "05_processed" / "map_cells.csv").exists() else pd.DataFrame()
    qa = json.loads((run / "06_statistics" / "map_qa.json").read_text(encoding="utf-8")) if (run / "06_statistics" / "map_qa.json").exists() else {}
    ch = pd.read_csv(run / "04_numerics" / "dt_choice.csv") if (run / "04_numerics" / "dt_choice.csv").exists() else pd.DataFrame()
    fx = pd.read_csv(run / "06_statistics" / "factorial_effects.csv") if (run / "06_statistics" / "factorial_effects.csv").exists() else pd.DataFrame()
    fact = pd.read_csv(run / "05_processed" / "factorial_cells.csv") if (run / "05_processed" / "factorial_cells.csv").exists() else pd.DataFrame()
    synth = json.loads((run / "03_tests" / "synthetic_tests.json").read_text(encoding="utf-8")) if (run / "03_tests" / "synthetic_tests.json").exists() else {}

    def cell(a, b):
        if cells.empty:
            return None
        h = cells[np.isclose(cells.i_flex, a) & np.isclose(cells.i_ext, b)]
        return h.iloc[0] if len(h) else None

    r36, r42 = cell(36, 36), cell(42, 42)
    r34, r46 = cell(34, 34), cell(46, 46)
    modes = cells["mode_type"].value_counts().to_dict() if len(cells) else {}
    n_inact = int((cells.mode_type == "inactive").sum()) if len(cells) else 0
    n_uni = int((cells.mode_type == "unilateral").sum()) if len(cells) else 0
    n_mixed = int((cells.mixed == 1).sum()) if len(cells) and "mixed" in cells.columns else 0
    st = pd.read_csv(run / "04_numerics" / "dt_f02_status.csv") if (run / "04_numerics" / "dt_f02_status.csv").exists() else pd.DataFrame()
    f02_pass, f02_fail = [], []
    if len(st):
        for r in st.itertuples():
            j = float(r.i_flex)
            if str(r.overall).lower() == "pass":
                f02_pass.append(int(j))
            else:
                f02_fail.append(int(j))
    f02_pass_s = ", ".join(str(x) for x in f02_pass) or "none"
    f02_fail_s = ", ".join(str(x) for x in f02_fail) or "none"
    claims = []

    def add(claim, table, column, filt, fig, status="confirmed"):
        claims.append({"claim": claim, "table": table, "column": column, "filter": filt, "figure": fig, "status": status})

    results = rf"""# Results (confirmed statements only)

Muscle forces \(F_F(t)\) and \(F_E(t)\) were scored on measured \((J_F,J_E)\) cells in model current units. Classes are operational. Primary evidence is frequency, overlap \(C\), peak antiphase error, pulse widths and duty. PLV is supplementary and is undefined when the Hilbert phase is not suitable; a high PLV can occur with either antiphase or coincident output.

## Map

{qa.get('n_cells', 232)} measured cells, 7520 trajectories in 232 measured points (survey n=20, dense n=100, four cells n=120: (40,40), (80,200), (160,80), (200,80)). Seeds are reused across some conditions, so these traces are not independent across the map. Unmeasured pairs are not coloured. Modal counts: {modes}. The only modal rest-of-both-muscles cell is (0,0); {n_uni} cells are modal unilateral ({n_inact} modal inactive). Mixed cells (modal share < 0.70; n={n_mixed}) are not described as a single regime; they are listed in mixed_cells.csv. Factorial class shares are not used in the article; factorial evidence is the verified continuous mean-difference contrasts.

On dt-confirmed (36,36) and (42,42), frequency goes from {_fmt(r36['freq_median'] if r36 is not None else np.nan, 2)} Hz to {_fmt(r42['freq_median'] if r42 is not None else np.nan, 2)} Hz, \(C\) from {_fmt(r36['C_median'] if r36 is not None else np.nan, 3)} to {_fmt(r42['C_median'] if r42 is not None else np.nan, 3)}, peak error from {_fmt(r36['peak_err_median'] if r36 is not None else np.nan, 1)}° to {_fmt(r42['peak_err_median'] if r42 is not None else np.nan, 1)}°. Along the observed 34–46 diagonal at the production step the same metrics go from {_fmt(r34['freq_median'] if r34 is not None else np.nan, 2)} to {_fmt(r46['freq_median'] if r46 is not None else np.nan, 2)} Hz and \(C\) {_fmt(r34['C_median'] if r34 is not None else np.nan, 3)} to {_fmt(r46['C_median'] if r46 is not None else np.nan, 3)}, but (38,38)–(41,41) are not used to locate a transition. Crossing \(C=0.25\) is an operational class cut, not a mechanism change.

## Numerical step

A comparison passes only if the entire 95% CI of the difference lies inside frozen tolerances. Continuous metrics and class shares are reported separately. (38,38)–(41,41) remain unconfirmed at production dt=0.0125 ms and are not a confirmed boundary. Of seven new production-pair points, J={f02_pass_s} passed; J={f02_fail_s} failed on class shares (dt_f02_status.csv). Points are labelled from that table, not by the rule “everything outside 38–41 is confirmed”. At (40,40), 0.003125 vs 0.0015625 ms: continuous metrics passed, class shares did not; this is not called “converged”. Frequency, \(C\) and phase at (0,0) are N/A (rest); rest-class stability is a separate positive status. An operational class threshold is not a bifurcation and is not a proven biological mechanism.

Factorial current×noise cells that were previously unchecked were compared at 0.0125 vs 0.00625 ms (n=200). Statuses are in dt_choice.csv; a failed cell’s factorial claim is marked numerically unconfirmed.

## Current × noise

Four conditions per asymmetric branch, n=100. The (120,120), σ=(6,6) series is one shared sample, not two. Contrasts in factorial_effects.csv are **differences of means** with unadjusted descriptive 95% CI (primary families frozen before looking; no multiplicity-adjusted significance claims). At the compared moderate σ, changing mean currents changes muscle output strongly; changing σ at fixed currents has a smaller effect on \(C\). Zero/near-zero noise is a separate control table, not evidence that “noise never matters”.

## Switches

Relative-noise switches change mean current **and** noise amplitude together. (36,36)↔(42,42) was additionally run at fixed σ=(1.8,1.8). Early metrics use the inclusive 0–400 ms window (401 samples at 1 ms) and are not the same estimator as stationary \(C\). Cycle summaries start after 400 ms. Sham is the same endpoint currents **and** both σ components (switch_protocol.csv). Stationary overlay is used only where current, noise and metric match (stationary_endpoints.csv). (0,0)→(20,20) is rhythm onset from rest of both muscles; the reverse is decay. Holm adjustment of early_C vs sham is computed separately inside `relative_noise` and inside `current_only_fixed_sigma`; comparisons with undefined \(p\) are N/A and are not entered as \(p=1\). The 95% CI of the mean difference remains descriptive and is not a Holm-adjusted CI. Settle times, F06, exact bifurcation and a causal “only current” claim for relative_noise are not used. A current-only numerical claim at the production step is not allowed: claim_gate.json has claim_allowed=false because class-share dt at (42,42) σ=(1.8,1.8) failed. Holm p-values do not replace that check. The 36↔42 series may be reported only as an observed early transient response at fixed σ.
"""
    add("232 measured points, 7520 trajectories; seeds reused across some conditions",
        "map_cells.csv / map_runs.csv", "n_runs", "all", "F01")
    add(f"only (0,0) modal inactive; {n_uni} modal unilateral", "map_cells.csv", "mode_type",
        "mode_type in {inactive,unilateral}", "F01")
    if r36 is not None and r42 is not None:
        add(f"(36,36) freq={_fmt(r36['freq_median'],2)} C={_fmt(r36['C_median'],3)}", "map_cells.csv", "freq_median,C_median", "i_flex=i_ext=36", "F02")
        add(f"(42,42) freq={_fmt(r42['freq_median'],2)} C={_fmt(r42['C_median'],3)}", "map_cells.csv", "freq_median,C_median", "i_flex=i_ext=42", "F02")
    add("(38-41) not used as a numerical boundary", "dt_choice.csv", "overall,continuous_status,class_share_status", "38<=J<=41", "F02", "numerically_unconfirmed")
    add("factorial contrasts are differences of means", "factorial_effects.csv", "estimator", "all", "F03")
    add("relative_noise changes current and sigma", "switch_protocol.csv", "intervention", "relative_noise", "F04-F05", "descriptive")
    add("no settle times / F06", "settle_choice.json", "use_in_article=false", "all", "omitted", "excluded")

    (run / "10_manuscript" / "results_section.md").write_text(results, encoding="utf-8")
    pd.DataFrame(claims).to_csv(run / "10_manuscript" / "claims_evidence.csv", index=False)
    dropped = """# Excluded or limited claims

1. Settle times, F06, direction-speed differences — sham rule failed previously; no new frozen rule passed independent sham and synthetic delays.
2. Exact bifurcation / numerical location of a boundary on 38–41 — production step unconfirmed; (40,40) class shares fail at 0.003125 vs 0.0015625 ms while continuous metrics pass.
3. Causal “current only” for relative_noise switches — those protocols change σ with |I|.
4. Stationary overlay on every switch panel — only when current, noise and metric match.
5. Equating 400 ms window C with last-5 s stationary C.
6. High early C on (20,20)→(0,0) as a qualitative rhythm.
7. (4,4) as rest onset.
8. Multiplicity-adjusted significance from unadjusted factorial CIs.
9. “Noise never matters” from zero-noise controls mixed into the 2×2.
10. PLV as the primary quality of alternation.
"""
    (run / "10_manuscript" / "dropped_conclusions.md").write_text(dropped, encoding="utf-8")
    (run / "final_report.md").write_text(results + "\n" + dropped, encoding="utf-8")
    write_json(run / "10_manuscript" / "synth.json", synth)
    append_log(run, "s07: manuscript")


if __name__ == "__main__":
    main()
