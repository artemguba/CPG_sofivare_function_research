"""TZ §2: reproduce the dt discrepancy with the original SpikingNN code and locate the stage where muscle output vanishes."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiment.article1_final.sim import _iapp
from experiment.article1_muscle.common import DT_REF_MS, N_JOBS_DEFAULT, STATIC_MS, append_log, md_table, write_json
from experiment.article1_muscle.metrics import static_score
from experiment.article1_muscle.model import MN_EXT, MN_FLEX, NEURON_NAMES, V_PEAK, extract, static
from experiment.article1_muscle.s00_setup import current_run
from experiment.article1_muscle.tests_kernel_equivalence import run_all as equivalence_all
from experiment.fullsys import build_fullsys

POINTS = {"exterior_2_2": (2.0, 2.0), "onset_6.25": (6.25, 6.25), "onset_6.5": (6.5, 6.5), "point_14_14": (14.0, 14.0)}
DTS = (0.2, 0.1, 0.05)
SEEDS = tuple(range(50000, 50012))
CPG_N_FLEX = NEURON_NAMES.index("CPG_N_Flex")
IA_IN_FLEX = NEURON_NAMES.index("Ia_IN_Flex")


def spikingnn_trace(label: str, i_f: float, i_e: float, dt: float, noise: float, seed: int, dur_ms: float = STATIC_MS) -> dict:
    """Original SpikingNN objects; records muscle input u, C_n, x, F and MN spikes every step."""
    np.random.seed(seed)
    system = build_fullsys(seed=seed, disabled=None, ic_noise_std=0.5)
    n = int(round(dur_ms / dt))
    rec = {k: np.zeros(n) for k in ("I_flex_noisy", "I_ext_noisy", "u_flex", "u_ext", "Cn_flex", "Cn_ext", "x_flex", "x_ext", "F_flex", "F_ext", "spk_mn_flex", "spk_mn_ext", "spk_cpg_n_flex", "spk_ia_in_flex", "Isyn_to_mn_flex")}
    for k in range(n):
        iapp = _iapp(i_f, i_e, noise)
        system.step(dt, Iapp=iapp)
        net, lim = system.net, system.Limb
        out = net.output
        rec["I_flex_noisy"][k], rec["I_ext_noisy"][k] = iapp[0], iapp[2]
        rec["u_flex"][k], rec["u_ext"][k] = net.V_out[0], net.V_out[1]
        rec["Cn_flex"][k], rec["Cn_ext"][k] = lim.Flexor.Cn, lim.Extensor.Cn
        rec["x_flex"][k], rec["x_ext"][k] = lim.Flexor.x, lim.Extensor.x
        rec["F_flex"][k], rec["F_ext"][k] = system.F_flex, system.F_ext
        rec["spk_mn_flex"][k], rec["spk_mn_ext"][k] = out[MN_FLEX] > 0, out[MN_EXT] > 0
        rec["spk_cpg_n_flex"][k], rec["spk_ia_in_flex"][k] = out[CPG_N_FLEX] > 0, out[IA_IN_FLEX] > 0
        rec["Isyn_to_mn_flex"][k] = float(np.sum(net.I_syn[MN_FLEX]))
    rec["t_ms"] = (np.arange(n) + 1) * dt
    return {"label": label, "i_flex": i_f, "i_ext": i_e, "dt_ms": dt, "noise_percent": noise, "seed": seed, "rec": rec}


def summarize_trace(tr: dict) -> dict:
    r, dt = tr["rec"], tr["dt_ms"]
    dur_s = r["t_ms"][-1] / 1000.0
    sc = static_score({"t_ms": r["t_ms"], "F_flex": r["F_flex"], "F_ext": r["F_ext"]})
    return {
        "label": tr["label"], "i_flex": tr["i_flex"], "i_ext": tr["i_ext"], "dt_ms": dt, "noise_percent": tr["noise_percent"], "seed": tr["seed"],
        "rate_cpg_n_flex_hz": r["spk_cpg_n_flex"].sum() / dur_s,
        "rate_ia_in_flex_hz": r["spk_ia_in_flex"].sum() / dur_s,
        "rate_mn_flex_hz": r["spk_mn_flex"].sum() / dur_s,
        "rate_mn_ext_hz": r["spk_mn_ext"].sum() / dur_s,
        "u_pulse_amplitude": float(r["u_flex"].max()),
        "u_charge_per_mn_spike": float(r["u_flex"].sum() * dt / max(r["spk_mn_flex"].sum(), 1)),
        "Isyn_to_mn_flex_p99": float(np.percentile(r["Isyn_to_mn_flex"], 99)),
        "Cn_flex_p99": float(np.percentile(r["Cn_flex"], 99)),
        "x_flex_p99": float(np.percentile(r["x_flex"], 99)),
        "F_flex_max": float(r["F_flex"].max()),
        "I_flex_noise_sd_per_step": float(np.std(r["I_flex_noisy"])),
        "amp_flex": sc["amp_flex"], "amp_ext": sc["amp_ext"], "freq_hz": sc["freq_hz"], "plv": sc["plv"],
        "phase_error_deg": sc["phase_error_deg"], "coactivation": sc["coactivation"], "muscle_working": sc["muscle_working"], "fail_reasons": sc["fail_reasons"],
    }


def _job_trace(label, i_f, i_e, dt, noise, seed):
    tr = spikingnn_trace(label, i_f, i_e, dt, noise, seed)
    return summarize_trace(tr), tr


def _job_kernel(label, i_f, i_e, dt, scheme, noise, seed):
    r = static(i_f, i_e, seed, dt_ms=dt, scheme=scheme, noise_percent=noise)
    sc = static_score(r)
    dur_s = STATIC_MS / 1000.0
    return {
        "label": label, "i_flex": i_f, "i_ext": i_e, "dt_ms": dt, "scheme": scheme, "noise_percent": noise, "seed": seed,
        **{f"rate_{NEURON_NAMES[j]}_hz": r["spike_count"][j] / dur_s for j in range(len(NEURON_NAMES))},
        "Cn_flex_p99": float(np.percentile(r["Cn_flex"], 99)), "x_flex_p99": float(np.percentile(r["x_flex"], 99)),
        **{k: sc[k] for k in ("amp_flex", "amp_ext", "freq_hz", "plv", "phase_error_deg", "coactivation", "muscle_working", "fail_reasons")},
    }


def per_spike_table() -> pd.DataFrame:
    system = build_fullsys(seed=50000, disabled=None, ic_noise_std=0.5)
    p = extract(system)["params"]
    W = p["W"]
    rows = []
    for dt in (0.2, 0.1, 0.05, 0.025, 0.0125):
        for scheme in ("legacy", "fixed"):
            pulse = V_PEAK if scheme == "legacy" else V_PEAK * DT_REF_MS / dt
            sig_scale = 1.0 if scheme == "legacy" else np.sqrt(DT_REF_MS / dt)
            rows.append(
                {
                    "dt_ms": dt, "scheme": scheme, "spike_pulse_amplitude": pulse, "spike_pulse_integral_mV_ms": pulse * dt,
                    "dI_syn_per_spike_CPG_N_Flex_to_MN_Flex": dt * W[MN_FLEX, CPG_N_FLEX] * pulse,
                    "dI_syn_per_spike_CPG_N_Flex_to_Ia_IN_Flex": dt * W[IA_IN_FLEX, CPG_N_FLEX] * pulse,
                    "dCn_per_MN_spike": dt * p["mus"][0, 0] * pulse,
                    "x_at_dCn_single_spike": (dt * p["mus"][0, 0] * pulse) ** p["mus"][0, 5] / ((dt * p["mus"][0, 0] * pulse) ** p["mus"][0, 5] + p["mus"][0, 6] ** p["mus"][0, 5]),
                    "noise_sd_per_step_at_14pA": 14.0 * 0.05 * sig_scale,
                    "noise_variance_rate_pA2_ms_at_14pA": (14.0 * 0.05 * sig_scale) ** 2 * dt,
                }
            )
    return pd.DataFrame(rows)


def units_check() -> dict:
    system = build_fullsys(seed=50000, disabled=None, ic_noise_std=0.5)
    p = extract(system)["params"]
    tau = p["tau"]
    nz = tau[tau != 0]
    return {
        "synaptic_tau_rate_1_per_ms_unique": sorted(set(np.round(nz, 6).tolist())),
        "synaptic_tau_ms_unique": sorted(set(np.round(1.0 / nz, 3).tolist())),
        "muscle_tau_c_rate_1_per_ms": float(p["mus"][0, 3]), "muscle_tau_c_ms": float(1.0 / p["mus"][0, 3]),
        "muscle_tau_1_rate_1_per_ms": float(p["mus"][0, 4]), "muscle_tau_1_ms": float(1.0 / p["mus"][0, 4]),
        "muscle_w": float(p["mus"][0, 0]), "muscle_A": float(p["mus"][0, 1]), "muscle_N": float(p["mus"][0, 2]), "muscle_m": float(p["mus"][0, 5]), "muscle_k": float(p["mus"][0, 6]),
        "pendulum_time_conversion": "w += 0.001*dt*(...)/J; q += 0.001*dt*w_prev  (dt в мс → с; w в рад/с)",
        "izhikevich_time_unit": "dV/dt в мВ/мс; dt в мс; a, tau в 1/мс",
        "spike_output": "output = V_peak (30) ровно на один шаг; I_syn += dt*(-I_syn*tau + W*output); C_n += dt*(w*u - C_n*tau_c)",
        "update_order": "net.step(Iaff = afferents(t-1)) → V_out = P·output(t) → muscles(u=V_out) → limb(F(t)) → afferents(t)",
        "noise": "I + N(0, 0.05·max(|I|,1)) независимо на каждом шаге: σ шага не зависит от dt, поэтому интенсивность белого шума σ²·dt ∝ dt",
    }


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    out = run / "04_numerics"
    append_log(run, "s01: kernel equivalence vs SpikingNN")
    eq = pd.DataFrame(equivalence_all())
    eq.to_csv(run / "03_tests" / "kernel_equivalence_vs_spikingnn.csv", index=False)
    append_log(run, f"s01: equivalence pass {int(eq['pass'].sum())}/{len(eq)}; max|dF|={eq[['maxabs_F_flex','maxabs_F_ext']].to_numpy().max():.3g}; max|dV|={eq['maxabs_V'].max():.3g}")

    jobs = [(lab, *ij, dt, noise, 50000) for lab, ij in POINTS.items() for dt in DTS for noise in (0.05, 0.0)]
    append_log(run, f"s01: original SpikingNN traces, {len(jobs)} runs")
    res = Parallel(n_jobs=n_jobs, prefer="processes")(delayed(_job_trace)(*j) for j in jobs)
    summ = pd.DataFrame([r[0] for r in res])
    summ.to_csv(out / "dt_diagnosis_spikingnn_traces_summary.csv", index=False)
    tdir = run / "traces" / "dt_diagnosis"
    tdir.mkdir(parents=True, exist_ok=True)
    for _, tr in res:
        r = tr["rec"]
        step = max(1, int(round(1.0 / tr["dt_ms"])))
        n = r["t_ms"].size // step
        dec = {"t_ms": r["t_ms"][step - 1 :: step][:n]}
        for k, v in r.items():
            if k == "t_ms":
                continue
            v2 = v[: n * step].reshape(n, step)
            dec[k] = v2.sum(1) if k.startswith("spk_") else (v2.sum(1) * tr["dt_ms"] if k.startswith("u_") else v2[:, -1])
        name = f"{tr['label']}_dt{tr['dt_ms']}_noise{tr['noise_percent']}_seed{tr['seed']}.csv"
        pd.DataFrame(dec).rename(columns={"u_flex": "u_charge_flex_per_ms", "u_ext": "u_charge_ext_per_ms"}).to_csv(tdir / name, index=False)

    kjobs = [(lab, *ij, dt, sch, 0.05, s) for lab, ij in POINTS.items() for dt in DTS for sch in ("legacy", "fixed") for s in SEEDS]
    kjobs += [(lab, *ij, dt, sch, 0.0, 50000) for lab, ij in POINTS.items() for dt in DTS for sch in ("legacy", "fixed")]
    kres = pd.DataFrame(Parallel(n_jobs=n_jobs, prefer="processes")(delayed(_job_kernel)(*j) for j in kjobs))
    kres.to_csv(out / "dt_diagnosis_kernel_runs.csv", index=False)
    agg = (
        kres.groupby(["label", "scheme", "noise_percent", "dt_ms"])
        .agg(n=("seed", "size"), k_working=("muscle_working", "sum"), rate_CPG_N_Flex=("rate_CPG_N_Flex_hz", "median"), rate_Ia_IN_Flex=("rate_Ia_IN_Flex_hz", "median"),
             rate_MN_Flex=("rate_MN_Flex_hz", "median"), Cn_p99=("Cn_flex_p99", "median"), x_p99=("x_flex_p99", "median"), amp_flex=("amp_flex", "median"), freq_hz=("freq_hz", "median"))
        .reset_index()
    )
    agg.to_csv(out / "dt_diagnosis_kernel_summary.csv", index=False)
    pst = per_spike_table()
    pst.to_csv(out / "dt_per_spike_charge_and_noise.csv", index=False)
    uc = units_check()
    write_json(out / "dt_units_order_noise_check.json", uc)

    s = summ[summ["label"] == "point_14_14"].set_index(["dt_ms", "noise_percent"])
    lines = [
        "# Диагностика зависимости мышечного выхода от dt (ТЗ §2)\n",
        f"Эквивалентность независимого ядра (`model.py`, схема legacy) исходному SpikingNN: {int(eq['pass'].sum())}/{len(eq)} сравнений "
        f"(4 точки × 3 dt × [шум 5% seed 50000, 50001; без шума], 3 с, каждый шаг): max|ΔF| = {eq[['maxabs_F_flex','maxabs_F_ext']].to_numpy().max():.2g}, "
        f"max|Δq| = {eq['maxabs_q'].max():.2g}, max|ΔV| = {eq['maxabs_V'].max():.2g} мВ. Таблица: `03_tests/kernel_equivalence_vs_spikingnn.csv`.\n",
        "## Воспроизведение исходным SpikingNN (seed 50000, 10 с)\n",
        "| точка | dt, мс | шум | CPG_N_Flex, Гц | Ia_IN_Flex, Гц | MN_Flex, Гц | C_n p99 | x p99 | F_flex max | muscle_working |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in summ.iterrows():
        lines.append(
            f"| {r['label']} | {r['dt_ms']} | {r['noise_percent']} | {r['rate_cpg_n_flex_hz']:.1f} | {r['rate_ia_in_flex_hz']:.1f} | {r['rate_mn_flex_hz']:.1f} | "
            f"{r['Cn_flex_p99']:.3f} | {r['x_flex_p99']:.3f} | {r['F_flex_max']:.3f} | {int(r['muscle_working'])} |"
        )
    lines += ["", "## Ядро, 12 seed (шум 5%) + шум 0: число рабочих реализаций\n", "| точка | схема | dt | k/n (шум 5%) | k (шум 0) | MN_Flex медиана, Гц | амплитуда F_flex медиана | f медиана, Гц |", "|---|---|---|---|---|---|---|---|"]
    for (lab, sch, dt), g in agg.groupby(["label", "scheme", "dt_ms"]):
        a = g[g["noise_percent"] == 0.05].iloc[0]
        b = g[g["noise_percent"] == 0.0].iloc[0]
        lines.append(f"| {lab} | {sch} | {dt} | {int(a['k_working'])}/{int(a['n'])} | {int(b['k_working'])}/1 | {a['rate_MN_Flex']:.1f} | {a['amp_flex']:.3f} | {a['freq_hz']:.2f} |")
    lines += ["", "## Заряд на спайк и шум\n", md_table(pst), "", "## Единицы, порядок обновления, шум\n"]
    lines += [f"- **{k}**: {v}" for k, v in uc.items()]
    write_md = out / "dt_diagnosis.md"
    write_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    append_log(run, f"s01: done; (14,14) legacy MN rate by dt: " + ", ".join(f"{dt}:{s.loc[(dt, 0.05), 'rate_mn_flex_hz']:.1f}Hz" for dt in DTS))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
