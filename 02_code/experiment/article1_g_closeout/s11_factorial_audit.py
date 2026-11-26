"""Reproduce 50 factorial effect rows; seed-coupling probe; optional seed-blocked CIs."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.common import append_log, write_json
from experiment.article1_g_closeout.paths import resolve_trace
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.s04_factorial import BRANCH, METRICS
from experiment.article1_g_final.stats import mean_diff_ci

COND4 = ("Iold_Sold", "Inew_Sold", "Iold_Snew", "Inew_Snew")


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_base_stream(seed: int, dt: float, duration: float, i_f: float, i_e: float, sf: float, se: float) -> dict:
    """IC and pre-scale Gaussian stream. z is drawn before multiplying by σ."""
    from experiment.article1_muscle.model import CHUNK_STEPS, extract
    from experiment.fullsys import build_fullsys
    np.random.seed(int(seed))
    system = build_fullsys(seed=int(seed), disabled=None, ic_noise_std=0.5)
    st = extract(system)["state"]
    v = np.asarray(st["V"], float).ravel()[:16]
    rec_every = max(1, int(round(1.0 / dt)))
    chunk = max(rec_every, (CHUNK_STEPS // rec_every) * rec_every)
    n_steps = int(round(duration / dt))
    n = min(chunk, n_steps)
    z = np.random.normal(size=(n, 2))
    return {
        "V0_sha256": hashlib.sha256(np.asarray(st["V"]).tobytes()).hexdigest(),
        "z_head_sha256": hashlib.sha256(z[:256].tobytes()).hexdigest(),
        "z_head8": z[:8].tolist(),
        "n_z": int(z.shape[0]),
        "i_flex": i_f, "i_ext": i_e, "sigma": [sf, se],
        "V0_16": v.tolist(),
    }


def independent_effects(gmap: dict, br: str) -> list[dict]:
    rows = []

    def one(a, b, label, estimator="difference_of_means"):
        for col, name in METRICS:
            d, lo, hi = mean_diff_ci(a[col], b[col]) if len(a) and len(b) else (np.nan, np.nan, np.nan)
            rows.append({"branch": br, "contrast": label, "metric": name, "estimator": estimator,
                         "diff": d, "lo": lo, "hi": hi, "n_a": int(len(a)), "n_b": int(len(b)),
                         "multiplicity": "descriptive_unadjusted_95CI",
                         "note": "not a difference of medians; independent samples"})
    one(gmap["Inew_Sold"], gmap["Iold_Sold"], "ΔI|Sold  (Inew-Iold at Sold)")
    one(gmap["Inew_Snew"], gmap["Iold_Snew"], "ΔI|Snew  (Inew-Iold at Snew)")
    one(gmap["Iold_Snew"], gmap["Iold_Sold"], "ΔS|Iold  (Snew-Sold at Iold)")
    one(gmap["Inew_Snew"], gmap["Inew_Sold"], "ΔS|Inew  (Snew-Sold at Inew)")
    for col, name in METRICS:
        d1, lo1, hi1 = mean_diff_ci(gmap["Inew_Snew"][col], gmap["Iold_Snew"][col])
        d0, lo0, hi0 = mean_diff_ci(gmap["Inew_Sold"][col], gmap["Iold_Sold"][col])
        inter = d1 - d0 if np.isfinite(d1) and np.isfinite(d0) else np.nan
        se = np.sqrt(((hi1 - lo1) / 3.92) ** 2 + ((hi0 - lo0) / 3.92) ** 2) if np.isfinite(inter) else np.nan
        n00, n10 = int(len(gmap["Iold_Sold"])), int(len(gmap["Inew_Sold"]))
        n01, n11 = int(len(gmap["Iold_Snew"])), int(len(gmap["Inew_Snew"]))
        rows.append({"branch": br, "contrast": "interaction (ΔI|Snew - ΔI|Sold)", "metric": name,
                     "estimator": "difference_of_mean_differences", "diff": inter,
                     "lo": inter - 1.96 * se if np.isfinite(se) else np.nan,
                     "hi": inter + 1.96 * se if np.isfinite(se) else np.nan,
                     "n_a": n11, "n_b": n00, "n_00": n00, "n_10": n10, "n_01": n01, "n_11": n11,
                     "multiplicity": "descriptive_unadjusted_95CI",
                     "note": "not a difference of medians; independent samples"})
    return rows


def seed_blocked_effects(gmap: dict, br: str) -> list[dict]:
    rows = []
    frames = {c: g.set_index("noise_seed") for c, g in gmap.items()}
    seeds = set(frames["Iold_Sold"].index)
    for c in COND4:
        seeds &= set(frames[c].index)
    seeds = sorted(int(s) for s in seeds)

    def pair(ca, cb, label):
        for col, name in METRICS:
            diffs = []
            for s in seeds:
                xa, xb = frames[ca].loc[s, col], frames[cb].loc[s, col]
                if np.isfinite(xa) and np.isfinite(xb):
                    diffs.append(float(xa) - float(xb))
            d = np.array(diffs, float)
            if d.size < 8:
                mu = lo = hi = np.nan
                st = "UNDEFINED"
            else:
                mu = float(d.mean())
                se = float(d.std(ddof=1) / np.sqrt(d.size))
                lo, hi = mu - 1.96 * se, mu + 1.96 * se
                st = "ok"
            rows.append({"branch": br, "contrast": label, "metric": name,
                         "estimator": "seed_blocked_mean_of_paired_diffs",
                         "diff": mu, "lo": lo, "hi": hi, "n_pairs": int(d.size),
                         "n_complete_quads": len(seeds), "status": st,
                         "note": "secondary; frozen primary remains independent samples"})
    pair("Inew_Sold", "Iold_Sold", "ΔI|Sold  (Inew-Iold at Sold)")
    pair("Inew_Snew", "Iold_Snew", "ΔI|Snew  (Inew-Iold at Snew)")
    pair("Iold_Snew", "Iold_Sold", "ΔS|Iold  (Snew-Sold at Iold)")
    pair("Inew_Snew", "Inew_Sold", "ΔS|Inew  (Snew-Sold at Inew)")
    for col, name in METRICS:
        diffs = []
        for s in seeds:
            y = {c: frames[c].loc[s, col] for c in COND4}
            if all(np.isfinite(v) for v in y.values()):
                diffs.append(float((y["Inew_Snew"] - y["Iold_Snew"]) - (y["Inew_Sold"] - y["Iold_Sold"])))
        d = np.array(diffs, float)
        if d.size < 8:
            mu = lo = hi = np.nan
        else:
            mu = float(d.mean())
            se = float(d.std(ddof=1) / np.sqrt(d.size))
            lo, hi = mu - 1.96 * se, mu + 1.96 * se
        rows.append({"branch": br, "contrast": "interaction (ΔI|Snew - ΔI|Sold)", "metric": name,
                     "estimator": "seed_blocked_four_term_interaction",
                     "diff": mu, "lo": lo, "hi": hi, "n_pairs": int(d.size),
                     "n_complete_quads": len(seeds),
                     "n_00": int(len(gmap["Iold_Sold"])), "n_10": int(len(gmap["Inew_Sold"])),
                     "n_01": int(len(gmap["Iold_Snew"])), "n_11": int(len(gmap["Inew_Snew"])),
                     "note": "secondary; frozen primary remains independent samples"})
    return rows


def main() -> dict:
    run = current_run()
    df = pd.read_csv(run / "05_processed" / "factorial_runs.csv", low_memory=False)
    old = pd.read_csv(run / "06_statistics" / "factorial_effects.csv") if (run / "06_statistics" / "factorial_effects.csv").exists() else pd.DataFrame()

    # shared baseline hashes
    fe = df[df.stage == "fact_fe_Iold_Sold"]
    ef = df[df.stage == "fact_ef_Iold_Sold"]
    n_ident = 0
    n_cmp = 0
    ident_seeds = []
    for s in sorted(set(fe.noise_seed.astype(int)) & set(ef.noise_seed.astype(int))):
        t1 = fe[fe.noise_seed == s].trace.iloc[0]
        t2 = ef[ef.noise_seed == s].trace.iloc[0]
        p1, p2 = resolve_trace(run, t1), resolve_trace(run, t2)
        n_cmp += 1
        if p1 and p2 and _sha(p1) == _sha(p2):
            n_ident += 1
            ident_seeds.append(int(s))
    shared = (n_cmp == 100 and n_ident == 100)
    write_json(run / "06_statistics" / "factorial_shared_baseline.json", {
        "shared": shared, "n_compared": n_cmp, "n_byte_identical": n_ident,
        "n_fe_base": int(len(fe)), "n_ef_base": int(len(ef)),
        "note": "one sample of 100 runs at (120,120) sigma=(6,6), not two independent samples" if shared
        else "seeds match but NPZ bytes differ or files missing",
    })

    # seed coupling: four conditions of fe branch, seed 140000
    spec = BRANCH["fe"]
    conds = [
        ("Iold_Sold", *spec["I_old"], *spec["S_old"]),
        ("Inew_Sold", *spec["I_new"], *spec["S_old"]),
        ("Iold_Snew", *spec["I_old"], *spec["S_new"]),
        ("Inew_Snew", *spec["I_new"], *spec["S_new"]),
    ]
    probes = {}
    for name, i_f, i_e, sf, se in conds:
        probes[name] = probe_base_stream(140000, 0.0125, 10000.0, i_f, i_e, sf, se)
    z_hashes = {k: v["z_head_sha256"] for k, v in probes.items()}
    v_hashes = {k: v["V0_sha256"] for k, v in probes.items()}
    coupled = len(set(z_hashes.values())) == 1 and len(set(v_hashes.values())) == 1
    write_json(run / "06_statistics" / "seed_coupling_test.json", {
        "seed": 140000, "dt_ms": 0.0125, "duration_ms": 10000.0,
        "coupled_base_stream": coupled,
        "V0_hashes": v_hashes, "z_head_hashes": z_hashes,
        "z_head8_Iold_Sold": probes["Iold_Sold"]["z_head8"],
        "n_z": probes["Iold_Sold"]["n_z"],
        "method": "np.random.seed(seed); build_fullsys(seed); first-chunk np.random.normal before σ scale",
        "note": "matching seed numbers alone are not evidence; hashes of IC and pre-scale z are.",
    })

    frozen_rows = []
    blocked_rows = []
    for br, spec in BRANCH.items():
        gmap = {cond: df[df.stage == st].copy() for cond, st in spec["stages"].items()}
        frozen_rows += independent_effects(gmap, br)
        if coupled:
            blocked_rows += seed_blocked_effects(gmap, br)
    frozen = pd.DataFrame(frozen_rows)
    frozen.to_csv(run / "06_statistics" / "factorial_effects_frozen.csv", index=False)
    if blocked_rows:
        pd.DataFrame(blocked_rows).to_csv(run / "06_statistics" / "factorial_effects_seed_blocked.csv", index=False)

    # compare to pre-existing table
    cmp_rows = []
    if len(old):
        for _, r in frozen.iterrows():
            hit = old[(old.branch == r.branch) & (old.contrast == r.contrast) & (old.metric == r.metric)]
            if hit.empty:
                cmp_rows.append({**r.to_dict(), "old_diff": np.nan, "abs_diff": np.nan, "match": False})
                continue
            od = float(hit.iloc[0]["diff"])
            d = abs(float(r["diff"]) - od) if np.isfinite(r["diff"]) and np.isfinite(od) else np.nan
            cmp_rows.append({**{k: r[k] for k in ("branch", "contrast", "metric", "diff", "lo", "hi")},
                             "old_diff": od, "abs_diff": d, "match": bool(np.isfinite(d) and d < 1e-12)})
    if coupled and blocked_rows:
        blk = pd.DataFrame(blocked_rows)
        for _, r in frozen.iterrows():
            hit = blk[(blk.branch == r.branch) & (blk.contrast == r.contrast) & (blk.metric == r.metric)]
            if hit.empty:
                continue
            cmp_rows.append({"branch": r.branch, "contrast": r.contrast, "metric": r.metric,
                             "independent_diff": r["diff"], "independent_lo": r["lo"], "independent_hi": r["hi"],
                             "blocked_diff": hit.iloc[0]["diff"], "blocked_lo": hit.iloc[0]["lo"],
                             "blocked_hi": hit.iloc[0]["hi"],
                             "primary": "independent_samples_frozen_plan"})
    pd.DataFrame(cmp_rows).to_csv(run / "06_statistics" / "factorial_methods_comparison.csv", index=False)

    methods = """# Factorial methods (article 1)

Primary estimator (frozen plan): difference of independent-sample means ± 1.96 SE, unadjusted descriptive 95% CI. Not a difference of medians. Not a multiplicity-adjusted significance family.

The (120,120), σ=(6,6) cell of the two branches is one shared sample of 100 realizations (byte-identical NPZ for matching seeds), not 200 independent runs.

Instrumental seed-coupling test (seed 140000): initial V and the pre-scale Gaussian stream z match across the four current×noise conditions. Same seed therefore shares the base RNG before σ scaling. This does **not** make the four force traces the same trajectory, because noise amplitude and mean current differ.

Seed-blocked paired contrasts are reported only as a secondary table (`factorial_effects_seed_blocked.csv`) because the frozen plan specified independent samples. The primary table is not switched according to which interval looks more favourable.
"""
    (run / "10_manuscript" / "factorial_methods.md").write_text(methods, encoding="utf-8")
    append_log(run, f"s11: frozen_rows={len(frozen)} coupled={coupled} shared_npz={shared}")
    return {"coupled": coupled, "shared": shared, "n_frozen": len(frozen)}


if __name__ == "__main__":
    main()
