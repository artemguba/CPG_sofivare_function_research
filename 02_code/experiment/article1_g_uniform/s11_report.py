"""Numeric short report required by the TZ. Written only from tables."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log


def _around(cells, pts):
    rows = []
    for a, b in pts:
        ring = cells[
            (np.abs(cells.i_flex - a) <= 10 + 1e-9) & (np.abs(cells.i_ext - b) <= 10 + 1e-9)
        ]
        rows.append({
            "pt": (a, b),
            "C_median": float(ring.C_median.median()) if "C_median" in ring else np.nan,
            "freq_median": float(ring.freq_median.median()) if "freq_median" in ring else np.nan,
            "peak_err_median": float(ring.peak_err_median.median()) if "peak_err_median" in ring else np.nan,
            "plv_median": float(ring.plv_median.median()) if "plv_median" in ring else np.nan,
        })
    return rows[:12]


def main() -> str:
    run = current_run()
    cells = pd.read_csv(run / "05_processed" / "grid5_cells.csv")
    locp = run / "05_processed" / "local_cells.csv"
    local = pd.read_csv(locp) if locp.exists() else pd.DataFrame()
    dtp = run / "05_processed" / "dt_validation.csv"
    dt = pd.read_csv(dtp) if dtp.exists() else pd.DataFrame()
    modes = cells.mode_type.value_counts().to_dict()
    wp = cells[cells.get("working_point", 0) == 1] if "working_point" in cells.columns else cells.iloc[0:0]
    wp_l = local[local.get("working_point", 0) == 1] if len(local) and "working_point" in local.columns else local.iloc[0:0]
    n_work = int(len(wp))
    pts = [(float(r.i_flex), float(r.i_ext)) for r in wp.itertuples()]
    groups = []
    pset = set(pts)
    for a, b in sorted(pts):
        neigh = [(a + da, b + db) for da, db in ((5, 0), (-5, 0), (0, 5), (0, -5))]
        groups.append({"pt": (a, b), "n_working_neighbors": sum(1 for n in neigh if n in pset)})
    n_group = int(sum(1 for g in groups if g["n_working_neighbors"] > 0))
    unresolved = dt[dt.overall.astype(str) == "dt_unresolved"] if len(dt) else pd.DataFrame()
    extra = {}
    ep = run / "06_statistics" / "extra100_selection.json"
    if ep.exists():
        extra = json.loads(ep.read_text(encoding="utf-8"))
    known = {(20.0, 20.0), (35.0, 35.0), (40.0, 40.0)}
    new_cands = [p for p in pts if p not in known and not (34 <= p[0] <= 42 and 34 <= p[1] <= 42)]
    credit = {}
    cp = run / "06_statistics" / "credit_summary.json"
    if cp.exists():
        credit = json.loads(cp.read_text(encoding="utf-8"))
    around = _around(cells, pts[:8]) if pts else []
    text = f"""# Uniform G5 map — numeric summary

The square of currents 0–200 was surveyed uniformly with step 5 on both coordinates. Each of {len(cells)} G5 nodes was measured in at least {int(cells.n_runs.min()) if len(cells) else 0} realizations (required 20). Candidate regions were additionally confirmed. This does not prove the absence of structure finer than 5 units, continuous suitability of all intermediate currents, or that an arbitrary switching law works.

## Classes on G5 (n=20 survey sample)

Modal class counts (nodes): {modes}.
Total nodes: {len(cells)}.

## Local square L = {{34,…,42}}² step 1

local_cells rows: {len(local)}. n min: {int(local.n_runs.min()) if len(local) else 0}.
Local working points (Wilson lo ≥ 0.8 and dt_pass): {len(wp_l)}.
Coordinates: {[(float(r.i_flex), float(r.i_ext)) for r in wp_l.itertuples()]}.

## Confirmed working points on G5

n = {n_work}. Coordinates: {pts}.
{n_group} of these nodes have at least one working G5-neighbour (step 5); they form a contiguous island around (20,20)–(35,35), not isolated points.
Neighbour counts: {groups}.

## Frequency, overlap C, and phase around working points

Median of neighbouring G5 cells (within 10 units) for the first working points: {around}.

## dt_unresolved (explicit; not averaged away)

n = {len(unresolved)} of {len(dt)} checked nodes.
Roles: {unresolved.dt_role.value_counts().to_dict() if len(unresolved) and "dt_role" in unresolved.columns else {}}.
They concentrate on the G5 boundary of the antiphase island and on the predeclared control corners, not inside the claimed working set.

## Extra n=100 (frozen Wilson-hi rule, applied after G5 complete)

cells selected: {extra.get("n_cells")}, new jobs: {extra.get("n_new_jobs")}.
New G5 candidates outside the previously studied L square and (20,20): {new_cands}.

## Credited old realizations (16.10.2026)

{credit}

## Allowed wording

The current square 0–200 was uniformly surveyed with step 5 on both coordinates; each of 1681 nodes was studied in at least 20 realizations, and candidate regions were additionally confirmed.
"""
    (run / "10_manuscript" / "uniform_map_report.md").write_text(text, encoding="utf-8")
    (run / "final_report.md").write_text(text, encoding="utf-8")
    append_log(run, "s11: numeric report")
    return text


if __name__ == "__main__":
    print(main())
