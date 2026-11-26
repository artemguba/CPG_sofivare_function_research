"""Settle-rule train/test, directed switches, 0-400 ms, phase sectors, censoring."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_final.common import (
    N_FACT, N_PHASE, N_SWITCH, SEED_PHASE0, SEED_SHAM_TEST0, SEED_SHAM_TRAIN0, SEED_SWITCH0,
    SIGMA_120, SIGMA_190_50, SIGMA_50_190, T_END_MS, T_SWITCH_MS, append_log, incremental_jobs,
    n_jobs_for_dt, rel_sigma, wilson_ci, write_json,
)
from experiment.article1_g_final.jobs import job_switch
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.scoring import cycles_on_segment
from experiment.article1_muscle.model import static

KEYS_SW = ("pair", "noise_seed", "dt_ms", "noise_mode", "sham")


def _load_cyc(path: str) -> list:
    p = Path(str(path)) if path else Path()
    if not path or not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8"))


def pick_dirs(run: Path) -> list[tuple]:
    ch = json.loads((run / "06_statistics" / "dt_choice.json").read_text(encoding="utf-8"))
    excl = set(ch.get("excluded_from_boundary") or [])
    ina = json.loads((run / "06_statistics" / "inactive_points.json").read_text(encoding="utf-8"))

    def ok(a, b):
        return f"({a:g},{b:g})" not in excl

    out = []
    if ok(36, 36) and ok(42, 42):
        out.append(("boundary", 36.0, 36.0, 42.0, 42.0))
    elif ok(34, 34) and ok(44, 44):
        out.append(("boundary", 34.0, 34.0, 44.0, 44.0))
    if ok(120, 120) and ok(50, 190):
        out.append(("sym_asym_ef", 120.0, 120.0, 50.0, 190.0))
    if ok(120, 120) and ok(190, 50):
        out.append(("sym_asym_fe", 120.0, 120.0, 190.0, 50.0))
    out.append(("within", 20.0, 20.0, 32.0, 32.0))
    pts = ina.get("points") or []
    if pts:
        p = pts[0]
        out.append(("onset", float(p["i_flex"]), float(p["i_ext"]), 20.0, 20.0))
    return out


def ref_from_static(g: pd.DataFrame) -> dict:
    per = g["period_ms"] if "period_ms" in g.columns else (1000.0 / g["freq_hz"].replace(0, np.nan))
    c = g["C"] if "C" in g.columns else g.get("post_C", pd.Series(dtype=float))
    typ = str(g["atlas_type"].mode().iloc[0]) if "atlas_type" in g and g["atlas_type"].notna().any() else "inactive"
    return {
        "period_med": float(per.median()) if per.notna().any() else np.nan,
        "C_med": float(c.median()) if hasattr(c, "median") and c.notna().any() else np.nan,
        "p_lo": float(per.quantile(0.05)) if per.notna().any() else np.nan,
        "p_hi": float(per.quantile(0.95)) if per.notna().any() else np.nan,
        "c_lo": float(c.quantile(0.05)) if hasattr(c, "quantile") and c.notna().any() else np.nan,
        "c_hi": float(c.quantile(0.95)) if hasattr(c, "quantile") and c.notna().any() else np.nan,
        "type": typ,
    }


def apply_rule(cyc: list, ref: dict, rule: str) -> dict:
    out = {"rule": rule, "t_first_hit_ms": np.nan, "t_confirm_ms": np.nan, "n_confirm": np.nan,
           "settled": 0, "censored": 1, "n_missed": 0}
    if ref.get("type") == "inactive":
        if not cyc:
            out.update({"t_first_hit_ms": 0.0, "t_confirm_ms": 2000.0, "n_confirm": 0, "settled": 1, "censored": 0})
        return out
    if not cyc:
        return out
    out["n_missed"] = int(sum(r.get("missed_ext", 0) for r in cyc))
    nneed = 6 if rule == "C" else 4
    flags = []
    for r in cyc:
        p, c = r.get("period_ms", np.nan), r.get("C", np.nan)
        if rule == "A":
            ok = np.isfinite(p) and np.isfinite(ref["period_med"]) and abs(p - ref["period_med"]) <= 0.20 * ref["period_med"]
            ok = ok and np.isfinite(c) and abs(c - ref["C_med"]) <= 0.10
        elif rule == "B":
            ok = np.isfinite(p) and ref["p_lo"] <= p <= ref["p_hi"] and np.isfinite(c) and ref["c_lo"] <= c <= ref["c_hi"]
        else:
            ok = np.isfinite(c) and abs(c - ref["C_med"]) <= 0.10
        flags.append(bool(ok))
    hit = next((i for i, f in enumerate(flags) if f), None)
    if hit is not None:
        out["t_first_hit_ms"] = float(cyc[hit]["t_from_ref_ms"])
    for i in range(0, len(flags) - nneed + 1):
        if all(flags[i : i + nneed]):
            last = cyc[i + nneed - 1]
            out.update({"t_confirm_ms": float(last["t_from_ref_ms"]), "n_confirm": int(i + nneed),
                        "settled": 1, "censored": 0})
            return out
    return out


def job_phase(pair, i0f, i0e, i1f, i1e, seed, dt, run_s, sector):
    rec = static(i0f, i0e, seed, duration_ms=8000.0, dt_ms=dt, scheme="fixed", rec_dt_ms=1.0,
                 i_min=0.0, i_max=250.0)
    cyc = cycles_on_segment(rec["t_ms"], rec["F_flex"], rec["F_ext"], 0.0, 8000.0, drop_edge=True)
    if len(cyc) >= 3:
        per = float(np.median([c["period_ms"] for c in cyc[-6:]]))
        t_last = float(cyc[-1]["t_peak_flex_ms"])
        t_sw = t_last + (int(sector) / 4.0) * per
        if t_sw < 6500 or t_sw > 9500:
            t_sw = 8000.0 + (int(sector) / 4.0) * per
    else:
        t_sw, per = 8000.0, np.nan
    sf0, se0 = rel_sigma(i0f, i0e)
    sf1, se1 = rel_sigma(i1f, i1e)
    row = job_switch(f"{pair}_ph{sector}", i0f, i0e, i1f, i1e, seed, dt, run_s, 0, "relative",
                     sf0, se0, sf1, se1, t_sw)
    row["phase_sector"] = int(sector)
    row["period_pre_ms"] = per
    return row


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    ch = json.loads((run / "06_statistics" / "dt_choice.json").read_text(encoding="utf-8"))
    dt = float(ch["dt_main_ms"])
    nj = n_jobs_for_dt(dt, n_jobs)
    dirs = pick_dirs(run)
    write_json(run / "06_statistics" / "switch_plan.json", {"dirs": dirs, "dt": dt})
    # sham train/test at unique endpoints
    ends = sorted({(a, b) for _, a, b, c, d in dirs} | {(c, d) for _, a, b, c, d in dirs})
    jobs = []
    for a, b in ends:
        sf, se = rel_sigma(a, b)
        for k in range(100):
            jobs.append((f"sham_{a:g}_{b:g}", a, b, a, b, SEED_SHAM_TRAIN0 + k, dt, str(run), 1, "relative", sf, se, sf, se, T_SWITCH_MS))
        for k in range(100):
            jobs.append((f"sham_{a:g}_{b:g}", a, b, a, b, SEED_SHAM_TEST0 + k, dt, str(run), 1, "relative", sf, se, sf, se, T_SWITCH_MS))
    for name, a, b, c, d in dirs:
        sf0, se0 = rel_sigma(a, b)
        sf1, se1 = rel_sigma(c, d)
        for k in range(N_SWITCH):
            jobs.append((f"{name}_fwd", a, b, c, d, SEED_SWITCH0 + k, dt, str(run), 0, "relative", sf0, se0, sf1, se1, T_SWITCH_MS))
            jobs.append((f"{name}_rev", c, d, a, b, SEED_SWITCH0 + k, dt, str(run), 0, "relative", sf1, se1, sf0, se0, T_SWITCH_MS))
    # factorial switches n=100, two directions from 120
    for tag, i1, s1 in (("fe", (190.0, 50.0), SIGMA_190_50), ("ef", (50.0, 190.0), SIGMA_50_190)):
        i0, s0 = (120.0, 120.0), SIGMA_120
        conds = [
            ("Iold_Sold", i0, s0, i0, s0),
            ("Inew_Sold", i1, s0, i1, s0),
            ("Iold_Snew", i0, s1, i0, s1),
            ("Inew_Snew", i1, s1, i1, s1),
        ]
        # switch: start at first of pair's control I/sigma, jump to the listed I and sigma
        # four conditions as TZ: oldI oldS; newI oldS; oldI newS; newI newS as ENDPOINTS of a jump from (Iold,Sold)
        jumps = [
            ("Iold_Sold", i0, s0),  # sham-like, skip here
            ("Inew_Sold", i1, s0),
            ("Iold_Snew", i0, s1),
            ("Inew_Snew", i1, s1),
        ]
        for cname, i_end, s_end in jumps[1:]:
            for k in range(N_FACT):
                jobs.append((f"fact_{tag}_{cname}", i0[0], i0[1], i_end[0], i_end[1], SEED_SWITCH0 + k, dt, str(run),
                             0, "absolute", s0[0], s0[1], s_end[0], s_end[1], T_SWITCH_MS))
    append_log(run, f"s05: switch+sham jobs={len(jobs)}")
    df = incremental_jobs(jobs, job_switch, run / "raw" / "switch_runs.csv", nj, KEYS_SW,
                          key_pos=(0, 5, 6, 9, 8), chunk=24)
    # refs from independent map/diag/fact static if present else sham post
    refs = {}
    sham = df[df["sham"] == 1]
    for (a, b), g in sham.groupby(["i_flex_0", "i_ext_0"]):
        g2 = g.copy()
        g2["period_ms"] = 1000.0 / g2["post_freq_hz"].replace(0, np.nan)
        g2["C"] = g2["post_C"]
        g2["atlas_type"] = g2["post_atlas_type"]
        refs[(round(float(a), 6), round(float(b), 6))] = ref_from_static(g2)
    # train/test split by seed
    train = df[(df["sham"] == 1) & (df["noise_seed"] < SEED_SHAM_TEST0)]
    test = df[(df["sham"] == 1) & (df["noise_seed"] >= SEED_SHAM_TEST0)]
    rule_scores = {}
    for rule in ("A", "B", "C"):
        per_end = {}
        for (a, b), g in train.groupby(["i_flex_0", "i_ext_0"]):
            ref = refs[(round(float(a), 6), round(float(b), 6))]
            k_ok = 0
            for rec in g.to_dict("records"):
                st = apply_rule(_load_cyc(rec.get("cycles_path") or ""), ref, rule)
                k_ok += int(st["settled"])
            per_end[f"({a:g},{b:g})"] = {"n": int(len(g)), "k": k_ok, "p": k_ok / len(g) if len(g) else np.nan}
        n_ok_end = sum(1 for v in per_end.values() if v["p"] >= 0.90)
        rule_scores[rule] = {"per_end": per_end, "n_ok_end": n_ok_end}
    chosen = max(rule_scores, key=lambda r: rule_scores[r]["n_ok_end"])
    use_settle = rule_scores[chosen]["n_ok_end"] == len(rule_scores[chosen]["per_end"]) and len(rule_scores[chosen]["per_end"]) > 0
    # test
    test_rep = {}
    for (a, b), g in test.groupby(["i_flex_0", "i_ext_0"]):
        ref = refs[(round(float(a), 6), round(float(b), 6))]
        k_ok = 0
        for rec in g.to_dict("records"):
            k_ok += int(apply_rule(_load_cyc(rec.get("cycles_path") or ""), ref, chosen)["settled"])
        test_rep[f"({a:g},{b:g})"] = {"n": int(len(g)), "k": k_ok, "p": k_ok / len(g) if len(g) else np.nan}
    write_json(run / "06_statistics" / "settle_choice.json", {
        "candidates": rule_scores, "chosen": chosen, "use_in_article": bool(use_settle),
        "test": test_rep,
        "note": "confirm time includes algorithm lag; first_hit reported separately",
    })
    rows, cyc_rows = [], []
    for rec in df.to_dict("records"):
        key = (round(float(rec["i_flex_1"]), 6), round(float(rec["i_ext_1"]), 6))
        ref = refs.get(key, {"period_med": np.nan, "C_med": np.nan, "type": "inactive", "p_lo": np.nan, "p_hi": np.nan, "c_lo": np.nan, "c_hi": np.nan})
        cyc = _load_cyc(rec.get("cycles_path") or "")
        st = apply_rule(cyc, ref, chosen)
        rows.append({**rec, **st, "use_settle": int(use_settle)})
        for c in cyc:
            cyc_rows.append({"pair": rec["pair"], "noise_seed": rec["noise_seed"], "sham": rec["sham"],
                             "noise_mode": rec["noise_mode"], **c})
    out = pd.DataFrame(rows)
    out.to_csv(run / "05_processed" / "switch_runs.csv", index=False)
    pd.DataFrame(cyc_rows).to_csv(run / "05_processed" / "switch_cycles.csv", index=False)
    g0 = out[(out["sham"] == 0) & (out["noise_mode"] == "relative") & (~out["pair"].astype(str).str.startswith("fact_"))]
    summ = []
    for pair, g in g0.groupby("pair"):
        n = int(len(g))
        k = int(g["settled"].sum())
        lo, hi = wilson_ci(k, n)
        settled = g[g["settled"] == 1]["n_confirm"]
        summ.append({
            "pair": pair, "n": n, "k_settled": k, "p_settled": k / n if n else np.nan, "p_lo": lo, "p_hi": hi,
            "n_censored": int(g["censored"].sum()),
            "median_n_confirm": float(settled.median()) if use_settle and len(settled) and k >= 0.5 * n else np.nan,
            "note": "median among all is undefined if <50% settled" if k < 0.5 * n else "",
            "from": f"({g['i_flex_0'].iloc[0]:g},{g['i_ext_0'].iloc[0]:g})",
            "to": f"({g['i_flex_1'].iloc[0]:g},{g['i_ext_1'].iloc[0]:g})",
        })
    pd.DataFrame(summ).to_csv(run / "06_statistics" / "switch_summary.csv", index=False)
    # phase sectors for first oscillating-to-oscillating dir
    osc = [d for d in dirs if d[0] in ("sym_asym_ef", "within", "boundary")]
    if osc:
        name, a, b, c, d = osc[0]
        ph_jobs = [(f"{name}_fwd", a, b, c, d, SEED_PHASE0 + 20 * s + k, dt, str(run), s)
                   for s in range(4) for k in range(N_PHASE)]
        append_log(run, f"s05: phase jobs={len(ph_jobs)}")
        pdf = incremental_jobs(ph_jobs, job_phase, run / "raw" / "phase_runs.csv", nj,
                               ("pair", "noise_seed", "dt_ms"), key_pos=(0, 5, 6), chunk=16)
        pdf.to_csv(run / "05_processed" / "phase_runs.csv", index=False)
    reps = []
    for pair, g in g0.groupby("pair"):
        gs = g[g["settled"] == 1] if use_settle else g
        if gs.empty:
            gs = g
        med = gs["early_C"].median() if "early_C" in gs else gs["post_C"].median()
        col = "early_C" if "early_C" in gs else "post_C"
        gs = gs.assign(dev=(gs[col] - med).abs()).sort_values(["dev", "noise_seed"])
        r = gs.iloc[0]
        reps.append({"pair": pair, "noise_seed": int(r["noise_seed"]), "trace": r.get("trace", ""),
                     "rule": "nearest median early_C, tie lower seed"})
    write_json(run / "06_statistics" / "representative_switches.json", {"points": reps})
    append_log(run, f"s05: chosen_rule={chosen} use={use_settle} pairs={len(summ)}")


if __name__ == "__main__":
    main()
