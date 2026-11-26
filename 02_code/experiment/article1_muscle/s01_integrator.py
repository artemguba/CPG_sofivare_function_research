"""01: Integrator and muscle-dynamics diagnosis. Must run before the map."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import CONV_AMP_REL, CONV_FREQ_HZ, N_JOBS_DEFAULT, STATIC_DURATION_MS, incremental_jobs, wilson_ci, write_json
from experiment.article1_muscle.fullsys_probe import probe_units
from experiment.article1_muscle.sim import run_pair
from experiment.article1_muscle.windows import score_static_last5

POINTS = ((6.5, 6.5, "onset"), (14.0, 14.0, "putative_centre"), (2.0, 2.0, "exterior"))
DTS = (0.2, 0.1, 0.05)
SEEDS_MAIN = list(range(41000, 41012))
SEEDS_EXTRA = list(range(41000, 41004))
NOISES = (0.0, 0.05)


def worker(i_flex, i_ext, seed, dt_ms, noise, patch, region):
    result = run_pair(
        float(i_flex),
        float(i_ext),
        int(seed),
        STATIC_DURATION_MS,
        noise_percent=float(noise),
        dt_ms=float(dt_ms),
        patch_spikes=bool(patch),
        record_internal=False,
    )
    scored = score_static_last5(result)
    amp = 0.5 * (scored["muscle_amp_flex"] + scored["muscle_amp_ext"])
    scored.update(
        {
            "i_flex": float(i_flex),
            "i_ext": float(i_ext),
            "region": region,
            "noise_seed": int(seed),
            "dt_ms": float(dt_ms),
            "noise_percent": float(noise),
            "patch_spikes": int(bool(patch)),
            "amp_mean": float(amp),
            "duration_ms": STATIC_DURATION_MS,
        }
    )
    return scored


def _save_trace(run_dir: Path, i_flex: float, i_ext: float, seed: int, dt_ms: float, noise: float, patch: bool, tag: str) -> None:
    result = run_pair(
        i_flex,
        i_ext,
        seed,
        STATIC_DURATION_MS,
        noise_percent=noise,
        dt_ms=dt_ms,
        patch_spikes=patch,
        record_internal=True,
        subsample_ms=1.0,
    )
    cols = ["t_ms", "I_flex", "I_ext", "F_flex", "F_ext", "Cn_flex", "Cn_ext", "x_flex", "x_ext", "u_mn_flex", "u_mn_ext", "V_cpg_n_flex", "V_cpg_n_ext"]
    df = pd.DataFrame({k: result[k] for k in cols})
    path = run_dir / "traces" / "integrator" / f"{tag}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    last = df[df["t_ms"] >= 5000]
    stage = {
        "tag": tag,
        "max_F": float(np.max(np.abs(df[["F_flex", "F_ext"]].to_numpy()))),
        "max_Cn_last5": float(np.max(last[["Cn_flex", "Cn_ext"]].to_numpy())) if len(last) else 0.0,
        "max_x_last5": float(np.max(last[["x_flex", "x_ext"]].to_numpy())) if len(last) else 0.0,
        "n_mn_pulses": int(np.sum(df["u_mn_flex"] > 0) + np.sum(df["u_mn_ext"] > 0)),
        "cpg_v_range": [float(df["V_cpg_n_flex"].min()), float(df["V_cpg_n_flex"].max())],
    }
    write_json(run_dir / "traces" / "integrator" / f"{tag}_stage.json", stage)


def main(run_dir: Path, n_jobs: int = N_JOBS_DEFAULT) -> dict:
    units = probe_units()
    write_json(run_dir / "06_statistics" / "integrator_units.json", units)
    jobs = []
    for i_f, i_e, region in POINTS:
        seeds = SEEDS_MAIN if region == "putative_centre" else SEEDS_EXTRA
        for dt in DTS:
            for nz in NOISES:
                for patch in (0, 1):
                    for s in seeds:
                        jobs.append((i_f, i_e, s, dt, nz, patch, region))
    raw = incremental_jobs(
        jobs,
        worker,
        run_dir / "raw" / "integrator_dt.csv",
        n_jobs,
        ("i_flex", "i_ext", "noise_seed", "dt_ms", "noise_percent", "patch_spikes", "region"),
        chunk=max(8, n_jobs),
    )
    raw.to_csv(run_dir / "05_processed" / "integrator_dt.csv", index=False)

    for dt in DTS:
        for patch in (0, 1):
            tag = f"I14_14_s41000_dt{dt}_n0_patch{patch}"
            _save_trace(run_dir, 14.0, 14.0, 41000, dt, 0.0, bool(patch), tag)
        tag_on = f"I6.5_6.5_s41000_dt{dt}_n0_patch1"
        _save_trace(run_dir, 6.5, 6.5, 41000, dt, 0.0, True, tag_on)

    centre = raw[(raw["region"] == "putative_centre") & (raw["noise_percent"] == 0.0) & (raw["patch_spikes"] == 1)]
    conv_rows = []
    blocked_reason = ""
    passed = True
    for dt, g in centre.groupby("dt_ms"):
        k = int(g["muscle_working"].sum())
        n = int(len(g))
        lo, hi = wilson_ci(k, n)
        conv_rows.append(
            {
                "dt_ms": float(dt),
                "n": n,
                "k_working": k,
                "p_working": k / n if n else float("nan"),
                "ci_low": lo,
                "ci_high": hi,
                "amp_mean": float(g["amp_mean"].mean()),
                "freq_mean": float(g["muscle_freq_hz"].mean()),
                "plv_mean": float(np.nanmean(g["muscle_plv"])),
                "phase_err_mean": float(np.nanmean(g["muscle_phase_error_180"])),
                "coact_mean": float(np.nanmean(g["muscle_coactivation"])),
            }
        )
    conv = pd.DataFrame(conv_rows)
    conv.to_csv(run_dir / "05_processed" / "integrator_convergence.csv", index=False)
    bydt = {round(float(r.dt_ms), 4): r for r in conv.itertuples()}
    if 0.05 in bydt and 0.1 in bydt:
        a05, a10 = float(bydt[0.05].amp_mean), float(bydt[0.1].amp_mean)
        f05, f10 = float(bydt[0.05].freq_mean), float(bydt[0.1].freq_mean)
        rel = abs(a05 - a10) / max(a10, 1e-12)
        freq_ok = abs(f05 - f10) < CONV_FREQ_HZ
        amp_ok = rel < CONV_AMP_REL and a05 > 0
        overlap = not (bydt[0.05].ci_high < bydt[0.1].ci_low or bydt[0.1].ci_high < bydt[0.05].ci_low)
        passed = bool(amp_ok and freq_ok and overlap)
        if not passed:
            blocked_reason = (
                f"Patched dt=0.05 vs 0.1 failed freeze rule: rel_amp={rel:.3f} "
                f"(limit {CONV_AMP_REL}), |dfreq|={abs(f05-f10):.3f} Hz (limit {CONV_FREQ_HZ}), CI overlap={overlap}."
            )
    else:
        passed = False
        blocked_reason = "Missing patched centre rows for dt=0.05 or 0.1."

    unpatched_05 = raw[(raw["region"] == "putative_centre") & (raw["dt_ms"] == 0.05) & (raw["patch_spikes"] == 0) & (raw["noise_percent"] == 0.0)]
    defect_reproduced = bool(len(unpatched_05) and float(unpatched_05["amp_mean"].max()) <= 1e-8)
    identity = _dt_ref_identity(raw)

    extra_ok = True
    extra_note = ""
    if not passed:
        extra_jobs = [(14.0, 14.0, s, 0.025, 0.0, 1, "putative_centre") for s in SEEDS_MAIN]
        extra = incremental_jobs(extra_jobs, worker, run_dir / "raw" / "integrator_dt_025.csv", n_jobs, ("i_flex", "i_ext", "noise_seed", "dt_ms", "noise_percent", "patch_spikes", "region"), chunk=max(6, n_jobs))
        extra.to_csv(run_dir / "05_processed" / "integrator_dt_025.csv", index=False)
        extra_note = "Also ran dt=0.025 ms after 0.05 vs 0.1 failed."
        extra_ok = False

    stats = {
        "defect_reproduced_unpatched_dt05_amp_zero": defect_reproduced,
        "patched_convergence_passed": passed,
        "blocked_reason": blocked_reason,
        "extra_dt025": extra_note,
        "convergence_table": conv.to_dict(orient="records"),
        "units": units,
        "strong_parameter_claims_allowed": bool(passed),
        "dt_ref_ms": 0.1,
        "extra_025_used_as_pass": extra_ok,
        "patched_matches_unpatched_at_dt_ref": identity,
        "where_unpatched_dt05_output_is_lost": _stage_loss(run_dir),
    }
    write_json(run_dir / "06_statistics" / "01_integrator.json", stats)
    _write_stage_md(run_dir, stats)
    return stats


def _dt_ref_identity(raw: pd.DataFrame) -> dict:
    sub = raw[(raw["region"] == "putative_centre") & (np.isclose(raw["dt_ms"], 0.1)) & (np.isclose(raw["noise_percent"], 0.0))]
    a = sub[sub["patch_spikes"] == 1].set_index("noise_seed")
    b = sub[sub["patch_spikes"] == 0].set_index("noise_seed")
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return {"n": 0, "max_rel_amp": None, "matched": False}
    rel = []
    for s in common:
        den = max(abs(float(b.loc[s, "amp_mean"])), 1e-12)
        rel.append(abs(float(a.loc[s, "amp_mean"]) - float(b.loc[s, "amp_mean"])) / den)
    return {"n": int(len(common)), "max_rel_amp": float(np.max(rel)), "matched": bool(np.max(rel) < 1e-6)}


def _stage_loss(run_dir: Path) -> str:
    import json

    path = run_dir / "traces" / "integrator"
    bits = []
    for tag in ("I14_14_s41000_dt0.05_n0_patch0", "I14_14_s41000_dt0.1_n0_patch0", "I14_14_s41000_dt0.05_n0_patch1"):
        f = path / f"{tag}_stage.json"
        if f.exists():
            bits.append(tag + " " + json.dumps(json.loads(f.read_text(encoding="utf-8")), ensure_ascii=False))
    if not bits:
        return "stage files not written"
    return " | ".join(bits)


def _write_stage_md(run_dir: Path, stats: dict) -> None:
    lines = [
        "# Integrator stage diagnosis",
        "",
        "Unpatched spike output is a one-step pulse of height V_peak. Synaptic and muscle updates multiply that pulse by dt, so the impulse per spike scales with the step.",
        "Neuron and muscle ODEs are in milliseconds. Limb mechanics multiply dt by 0.001 because gravity is in m/s^2.",
        "Synaptic tau is stored as a rate (1/tau_ms) by NameNetwork. Forward-Euler decay stays inside the stability region at dt = 0.05, 0.1 and 0.2 ms for the rates in this network.",
        "Applied noise is an independent Gaussian draw on every step, not a Wiener increment. Its integrated variance scales as T·dt·σ². The convergence rule uses zero noise.",
        "",
        f"Defect reproduced (unpatched dt=0.05 ms, zero noise, amplitude ~ 0 at (14, 14) pA): {stats.get('defect_reproduced_unpatched_dt05_amp_zero')}",
        f"Patched convergence passed: {stats.get('patched_convergence_passed')}",
        f"Blocked reason: {stats.get('blocked_reason') or 'none'}",
        f"Identity of patched and unpatched amplitude at dt = 0.1 ms: {stats.get('patched_matches_unpatched_at_dt_ref')}",
        "",
        "## Saved stage summaries",
        "",
        str(stats.get("where_unpatched_dt05_output_is_lost")),
        "",
    ]
    (run_dir / "06_statistics" / "integrator_stage_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")
