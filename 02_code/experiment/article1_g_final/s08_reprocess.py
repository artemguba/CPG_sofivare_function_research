"""Reclassify existing per-run tables. Do not resimulate the map."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_final.classify import FROZEN, reclassify_frame
from experiment.article1_g_final.common import append_log, write_json
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.stats import agg_point, sensitivity_shares
from experiment.article1_muscle.common import wilson_ci

SRC_NAME = "20261013_171512_b6e22e42d245"


def src_run() -> Path:
    from experiment.article1_g_final.common import PKG
    return PKG / SRC_NAME


def rel_trace(val, src: Path) -> str:
    if not isinstance(val, str) or not val.strip():
        return ""
    s = val.replace("\\", "/")
    if "traces/" in s:
        return "traces/" + s.split("traces/", 1)[1]
    try:
        return Path(val).resolve().relative_to(src.resolve()).as_posix()
    except Exception:
        return s


def _load(src: Path, rel: str) -> pd.DataFrame:
    p = src / rel
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, low_memory=False)


def _save_reclassified(run: Path, src: Path, rel_in: str, rel_out: str) -> pd.DataFrame:
    df = _load(src, rel_in)
    if df.empty:
        return df
    df["atlas_type_old"] = df["atlas_type"] if "atlas_type" in df else ""
    df["atlas_reason_old"] = df["atlas_reason"] if "atlas_reason" in df else ""
    df = reclassify_frame(df)
    if "trace" in df.columns:
        df["trace"] = [rel_trace(v, src) for v in df["trace"].tolist()]
    out = run / rel_out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def transition_table(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    if df.empty or "atlas_type_old" not in df:
        return pd.DataFrame()
    g = df.groupby(["atlas_type_old", "atlas_type"], dropna=False).size().reset_index(name="n")
    g["share"] = g["n"] / g["n"].sum()
    g["set"] = tag
    return g.sort_values("n", ascending=False)


def explain_transitions(tab: pd.DataFrame) -> list[str]:
    notes = []
    for rec in tab.to_dict("records"):
        a, b, n = rec["atlas_type_old"], rec["atlas_type"], int(rec["n"])
        if a == b or n == 0:
            continue
        if a == "inactive" and b == "unilateral":
            notes.append(f"{n}: inactive→unilateral (split rest vs one active muscle; not the zero-bug)")
        elif a == "inactive" and b == "inactive":
            continue
        elif a == "irregular" and b != "irregular":
            notes.append(f"{n}: irregular→{b} (freq-mismatch/pairing/CV order or zero-safe peak error)")
        elif b == "irregular" and a != "irregular":
            notes.append(f"{n}: {a}→irregular (freq mismatch or unpaired peaks now checked before C/phase)")
        else:
            notes.append(f"{n}: {a}→{b}")
    return notes


def zero_bug_check(df: pd.DataFrame) -> dict:
    """Zero handling did not change map labels on existing rows except via class split."""
    if df.empty:
        return {}
    c = pd.to_numeric(df.get("C"), errors="coerce") if "C" in df else pd.Series(dtype=float)
    pe = pd.to_numeric(df.get("phase_error_peaks_deg"), errors="coerce") if "phase_error_peaks_deg" in df else pd.Series(dtype=float)
    zc = int((c == 0).sum()) if len(c) else 0
    zp = int((pe == 0).sum()) if len(pe) else 0
    # rows where old==new, or old inactive and new unilateral (split, not zero-bug)
    same = df["atlas_type_old"] == df["atlas_type"]
    split = (df["atlas_type_old"] == "inactive") & (df["atlas_type"] == "unilateral")
    other = int((~same & ~split).sum())
    zero_and_other = 0
    if len(c):
        mask_z = (c == 0) | (pe == 0)
        zero_and_other = int((mask_z & ~same & ~split).sum())
    return {
        "n_C_exact_0": zc, "n_peak_err_exact_0": zp,
        "n_label_change_not_unilateral_split": other,
        "n_zero_and_non_split_change": zero_and_other,
        "note": "do not attribute unilateral split to the zero-bug",
    }


def main() -> None:
    run = current_run()
    src = src_run()
    write_json(run / "01_frozen_plan" / "classify_thresholds_frozen.json", FROZEN)
    tables = {
        "map": ("05_processed/map_runs.csv", "05_processed/map_runs.csv"),
        "fact": ("05_processed/factorial_runs.csv", "05_processed/factorial_runs.csv"),
        "dt": ("raw/dt_runs.csv", "raw/dt_runs.csv"),
        "dt003": ("raw/dt_0.003125.csv", "raw/dt_0.003125.csv"),
        "switch": ("05_processed/switch_runs.csv", "05_processed/switch_runs.csv"),
        "phase": ("05_processed/phase_runs.csv", "05_processed/phase_runs.csv"),
    }
    loaded = {}
    trans = []
    for tag, (rin, rout) in tables.items():
        df = _save_reclassified(run, src, rin, rout)
        loaded[tag] = df
        if df.empty:
            append_log(run, f"s08: missing {rin}")
            continue
        t = transition_table(df, tag)
        trans.append(t)
        t.to_csv(run / "06_statistics" / f"class_transition_{tag}.csv", index=False)
        append_log(run, f"s08: {tag} n={len(df)}")

    if trans:
        all_t = pd.concat(trans, ignore_index=True)
        all_t.to_csv(run / "06_statistics" / "class_transition_all.csv", index=False)

    mp = loaded.get("map", pd.DataFrame())
    if len(mp):
        zchk = zero_bug_check(mp)
        write_json(run / "06_statistics" / "zero_bug_check.json", zchk)
        notes = explain_transitions(transition_table(mp, "map"))
        write_json(run / "06_statistics" / "class_transition_notes.json", {"map": notes})
        inactive = mp[mp["atlas_type"] == "inactive"]
        uni_in_rest = 0
        if len(inactive):
            af = pd.to_numeric(inactive["amp_flex"], errors="coerce")
            ae = pd.to_numeric(inactive["amp_ext"], errors="coerce")
            uni_in_rest = int((((af >= 0.10) ^ (ae >= 0.10))).sum())
        write_json(run / "06_statistics" / "rest_class_qa.json", {
            "n_inactive": int(len(inactive)),
            "n_unilateral_inside_inactive": uni_in_rest,
            "n_unilateral": int((mp["atlas_type"] == "unilateral").sum()),
            "pass_no_unilateral_in_rest": uni_in_rest == 0,
        })
        pts = agg_point(mp)
        pts.to_csv(run / "05_processed" / "map_points.csv", index=False)
        rest_pts = []
        for rec in pts.to_dict("records"):
            n = int(rec["n_runs"])
            k = int(rec.get("k_inactive", 0))
            lo, hi = wilson_ci(k, n) if n else (np.nan, np.nan)
            if rec.get("mode_type") == "inactive" and np.isfinite(lo) and lo >= 0.80:
                rest_pts.append({**rec, "p_inactive_lo": lo, "p_inactive_hi": hi})
        write_json(run / "06_statistics" / "inactive_points.json", {
            "n": len(rest_pts),
            "points": [{"i_flex": r["i_flex"], "i_ext": r["i_ext"], "n_runs": r["n_runs"],
                        "p_inactive": r.get("p_inactive"), "lo": r.get("p_inactive_lo", r.get("lo_inactive"))}
                       for r in rest_pts],
        })
        sensitivity_shares(mp).to_csv(run / "06_statistics" / "class_sensitivity.csv", index=False)
        counts = mp.groupby(["i_flex", "i_ext", "atlas_type_old", "atlas_type"]).size().reset_index(name="n")
        counts.to_csv(run / "06_statistics" / "class_transition_by_point.csv", index=False)

    fact = loaded.get("fact", pd.DataFrame())
    if len(fact):
        keys = [c for c in ("stage", "i_flex", "i_ext", "dt_ms", "noise_mode") if c in fact.columns]
        rows = []
        for key, g in fact.groupby(keys, dropna=False):
            rec = {k: v for k, v in zip(keys, key if isinstance(key, tuple) else (key,))}
            rec.update(agg_point(g).iloc[0].to_dict())
            rows.append(rec)
        pd.DataFrame(rows).to_csv(run / "05_processed" / "factorial_points.csv", index=False)

    for extra in ("raw/dt_0.025.csv", "raw/dt_0.0125.csv", "raw/dt_0.00625.csv",
                  "raw/survey_runs.csv", "raw/diag_runs.csv", "raw/branch_runs.csv",
                  "raw/adapt_runs.csv", "raw/factorial_runs.csv", "raw/switch_runs.csv",
                  "raw/phase_runs.csv", "05_processed/switch_cycles.csv"):
        df = _load(src, extra)
        if df.empty:
            continue
        if "atlas_type" in df.columns:
            df["atlas_type_old"] = df["atlas_type"]
            df = reclassify_frame(df)
        if "trace" in df.columns:
            df["trace"] = [rel_trace(v, src) for v in df["trace"].tolist()]
        out = run / extra
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    append_log(run, "s08: reprocess done")


if __name__ == "__main__":
    main()
