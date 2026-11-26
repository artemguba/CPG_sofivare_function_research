"""per_run_metrics, grid5_cells, local_cells from muscle-force scores."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import boot_seed
from experiment.article1_g_closeout.stats import agg_cells, bootstrap_median_ci
from experiment.article1_g_uniform.common import DT_MS, N_SURVEY, SRC_RUN, g5_nodes, local_nodes
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log, write_json

KEEP = (
    "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode", "stage", "trace", "source",
    "amp_flex", "amp_ext", "n_cycles", "cv", "freq_hz", "freq_flex_hz", "freq_ext_hz",
    "C", "plv", "plv_usable", "phase_deg", "phase_deg_usable", "phase_error_peaks_deg",
    "atlas_type", "atlas_reason", "window_dfreq_hz", "share_1to1", "numeric_ok",
    "duration_ms", "sample", "role", "pulse_width_flex_ms", "pulse_width_ext_ms",
)


def _load_old_scores() -> pd.DataFrame:
    mp = pd.read_csv(SRC_RUN / "05_processed" / "map_runs.csv", low_memory=False)
    mp["source"] = "old"
    return mp


def _mark_phase_na(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("phase_deg", "phase_deg_usable", "phase_error_peaks_deg", "plv", "plv_usable"):
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce")
        bad = df.get("atlas_type").astype(str).isin(["inactive", "unilateral", "irregular"]) | (~np.isfinite(v))
        df.loc[bad, col] = np.nan
    return df


def _concat_existing(run) -> pd.DataFrame:
    old = _load_old_scores()
    parts = []
    cred_p = run / "05_processed" / "credited_old_all.csv"
    if cred_p.exists() and len(old):
        cred = pd.read_csv(cred_p)
        cred = cred[cred.protocol_ok == 1]
        if len(cred):
            m = cred.merge(old, on=["i_flex", "i_ext", "noise_seed"], how="left", suffixes=("", "_src"))
            if "atlas_type" not in m.columns and "atlas_type_src" in m.columns:
                m["atlas_type"] = m["atlas_type_src"]
            m["source"] = "old"
            m["sample"] = "credited_old"
            m["role"] = "credited_old"
            m["dt_ms"] = pd.to_numeric(m.get("dt_ms", DT_MS), errors="coerce").fillna(DT_MS)
            parts.append(m)
    for name, sample, role in (
        ("g5_runs.csv", "survey20", "g5_survey"),
        ("local_runs.csv", "local100", "L100"),
        ("pt2020_runs.csv", "local100", "working_seed_20_20"),
        ("extra100_runs.csv", "extra100", "extra100"),
        ("dt_runs.csv", "dt", "dt"),
    ):
        p = run / "raw" / name
        if p.exists() and p.stat().st_size > 0:
            d = pd.read_csv(p, low_memory=False)
            d["source"] = "new"
            d["sample"] = sample
            d["role"] = role
            parts.append(d)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True, sort=False)
    if "atlas_type" not in df.columns and "atlas_type_src" in df.columns:
        df["atlas_type"] = df["atlas_type_src"]
    df = df.drop_duplicates(subset=["i_flex", "i_ext", "noise_seed", "dt_ms"], keep="first")
    df = _mark_phase_na(df)
    return df


def _survey20(per: pd.DataFrame, run) -> pd.DataFrame:
    plan = pd.read_csv(run / "05_processed" / "g5_survey_plan.csv")
    keys = ["i_flex", "i_ext", "noise_seed"]
    plan = plan[keys].drop_duplicates()
    g = per.merge(plan, on=keys, how="inner")
    g = g.drop_duplicates(subset=keys)
    # production dt only
    if "dt_ms" in g.columns:
        g = g[np.isclose(pd.to_numeric(g.dt_ms, errors="coerce"), DT_MS)]
    return g


def _ci_width(cells: pd.DataFrame) -> pd.Series:
    out = []
    for r in cells.itertuples(index=False):
        mt = str(getattr(r, "mode_type", ""))
        lo = getattr(r, f"lo_{mt}", np.nan) if mt else np.nan
        hi = getattr(r, f"hi_{mt}", np.nan) if mt else np.nan
        try:
            out.append(float(hi) - float(lo))
        except (TypeError, ValueError):
            out.append(np.nan)
    return pd.Series(out, index=cells.index)


def _tag_working(cells: pd.DataFrame) -> pd.DataFrame:
    cells = cells.copy()
    lo = cells.get("lo_antiphase_peaks")
    cells["working_wilson"] = (pd.to_numeric(lo, errors="coerce") >= 0.8).astype(int)
    if "working_point" not in cells.columns:
        cells["working_point"] = 0
    if "dt_status" not in cells.columns:
        cells["dt_status"] = "not_checked"
    cells["ci_width_mode"] = _ci_width(cells)
    return cells


def _plv_ci(cells: pd.DataFrame, g5df: pd.DataFrame) -> pd.DataFrame:
    plv_med, plv_lo, plv_hi = [], [], []
    for _, r in cells.iterrows():
        h = g5df[np.isclose(g5df.i_flex, r.i_flex) & np.isclose(g5df.i_ext, r.i_ext)]
        col = "plv_usable" if "plv_usable" in h.columns else "plv"
        x = h[col].to_numpy() if col in h.columns else np.array([])
        med, lo, hi = bootstrap_median_ci(x, seed=boot_seed(f"{r.i_flex}_{r.i_ext}_plv"))
        if str(r.mode_type) == "inactive":
            med = lo = hi = np.nan
        plv_med.append(med)
        plv_lo.append(lo)
        plv_hi.append(hi)
    cells = cells.copy()
    cells["plv_median"] = plv_med
    cells["plv_lo"] = plv_lo
    cells["plv_hi"] = plv_hi
    return cells


def main() -> dict:
    run = current_run()
    df = _concat_existing(run)
    if df.empty:
        raise RuntimeError("no per-run rows yet")
    cols = [c for c in KEEP if c in df.columns]
    per = df[cols].copy()
    per.to_csv(run / "05_processed" / "per_run_metrics.csv", index=False)

    g5df = _survey20(per, run)
    missing = []
    for a, b in g5_nodes():
        h = g5df[np.isclose(g5df.i_flex, a) & np.isclose(g5df.i_ext, b)]
        if int(h.noise_seed.nunique()) < N_SURVEY:
            missing.append((a, b, int(h.noise_seed.nunique()) if len(h) else 0))
    if missing:
        append_log(run, f"s07: G5 survey incomplete {missing[:8]}")

    cells = agg_cells(g5df)
    cells = _plv_ci(cells, g5df)
    cells = _tag_working(cells)

    prod = per[np.isclose(pd.to_numeric(per.dt_ms, errors="coerce"), DT_MS)] if "dt_ms" in per.columns else per
    full = agg_cells(prod)
    full = _tag_working(full)
    n_full_map = {(float(r.i_flex), float(r.i_ext)): int(r.n_runs) for r in full.itertuples()}
    cells["n_full"] = [n_full_map.get((float(r.i_flex), float(r.i_ext)), int(r.n_runs)) for r in cells.itertuples()]
    cells["confirmatory"] = (cells["n_full"] >= 100).astype(int)
    cells.to_csv(run / "05_processed" / "grid5_cells.csv", index=False)
    full.to_csv(run / "06_statistics" / "grid_cells_full_n.csv", index=False)

    loc_nodes = local_nodes()
    loc_df = prod.copy()
    loc_df["_k"] = list(zip(loc_df.i_flex.round(6), loc_df.i_ext.round(6)))
    loc_keys = {(round(a, 6), round(b, 6)) for a, b in loc_nodes}
    loc_df = loc_df[loc_df["_k"].isin(loc_keys)].drop(columns=["_k"])
    if len(loc_df):
        local = agg_cells(loc_df)
        local = _tag_working(local)
        local.to_csv(run / "05_processed" / "local_cells.csv", index=False)
    else:
        local = pd.DataFrame()

    h20 = prod[np.isclose(prod.i_flex, 20.0) & np.isclose(prod.i_ext, 20.0)]
    summary = {
        "n_per_run": int(len(per)),
        "n_g5_cells": int(len(cells)),
        "n_g5_with_20": int((cells.n_runs >= N_SURVEY).sum()) if len(cells) else 0,
        "n_local_cells": int(len(local)),
        "n_local_with_100": int((local.n_runs >= 100).sum()) if len(local) else 0,
        "pt_20_20_n": int(h20.noise_seed.nunique()) if len(h20) else 0,
        "modal_counts_g5": cells.mode_type.value_counts().to_dict() if len(cells) else {},
        "g5_survey_missing_preview": missing[:12],
    }
    write_json(run / "06_statistics" / "metrics_summary.json", summary)
    dt_p = run / "05_processed" / "dt_validation.csv"
    if dt_p.exists():
        from experiment.article1_g_uniform.s08_dt import apply_working_flag
        apply_working_flag(run, pd.read_csv(dt_p))
    append_log(run, f"s07: {summary}")
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    main()
