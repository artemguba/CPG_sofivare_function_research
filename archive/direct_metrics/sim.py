"""Simulation helpers that always return full CPG and muscle traces."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from experiment.config import CPG_N_EXT_IDX, CPG_N_FLEX_IDX, DT
from experiment.fullsys import build_fullsys
from experiment.stimulus import EXT_CHANNELS, FLEX_CHANNELS

from experiment.article1_direct.common import NOISE_PERCENT


CurrentFn = Callable[[float], tuple[float, float]]


def _iapp(i_flex: float, i_ext: float, noise_percent: float) -> np.ndarray:
    scale_f = max(abs(i_flex), 1.0)
    scale_e = max(abs(i_ext), 1.0)
    val_flex = i_flex + np.random.normal(0.0, scale_f * noise_percent)
    val_ext = i_ext + np.random.normal(0.0, scale_e * noise_percent)
    iapp = np.zeros(4)
    for ch in FLEX_CHANNELS:
        iapp[ch] = val_flex
    for ch in EXT_CHANNELS:
        iapp[ch] = val_ext
    return iapp


def apply_basin_state(system: Any, spec: dict[str, float | int]) -> None:
    """Explicit initial-condition ensemble used for basin estimates."""
    rng = np.random.default_rng(int(spec["ic_seed"]))
    net = system.net
    n = int(net.N)
    v_noise = rng.normal(0.0, float(spec["v_std"]), n)
    phase_bias = float(spec["phase_bias_mV"])
    v_noise[: n // 2] += phase_bias
    v_noise[n // 2 :] -= phase_bias
    net.V = net.c + v_noise
    net.U = (net.c * net.b) * float(spec["u_scale"])
    syn = rng.normal(0.0, float(spec["syn_std"]), size=net.I_syn.shape)
    net.I_syn = syn
    net.V_prev = np.array(net.V, copy=True)
    net.U_prev = np.array(net.U, copy=True)
    net.output = np.zeros(n)

    flex = system.Limb.Flexor
    ext = system.Limb.Extensor
    flex.Cn = flex.Cn_prev = float(spec["muscle_cn_flex"])
    ext.Cn = ext.Cn_prev = float(spec["muscle_cn_ext"])
    flex.F = flex.F_prev = float(spec["muscle_f_flex"])
    ext.F = ext.F_prev = float(spec["muscle_f_ext"])
    system.Limb.Limb.set_init_conditions(
        q0=float(spec["q0"]),
        w0=float(spec["w0"]),
    )


def basin_spec(ic_seed: int) -> dict[str, float | int]:
    rng = np.random.default_rng(int(ic_seed))
    families = (
        {"v_std": 0.5, "phase_bias_mV": 0.0, "u_scale": 1.0},
        {"v_std": 2.0, "phase_bias_mV": 0.0, "u_scale": 1.0},
        {"v_std": 0.8, "phase_bias_mV": 15.0, "u_scale": 0.6},
        {"v_std": 0.8, "phase_bias_mV": -15.0, "u_scale": 1.4},
        {"v_std": 1.2, "phase_bias_mV": 8.0, "u_scale": 1.0},
    )
    fam = families[int(ic_seed) % len(families)]
    return {
        "ic_seed": int(ic_seed),
        "v_std": fam["v_std"],
        "phase_bias_mV": fam["phase_bias_mV"],
        "u_scale": fam["u_scale"],
        "syn_std": float(rng.uniform(0.0, 0.4)),
        "muscle_cn_flex": float(rng.uniform(0.0, 0.4)),
        "muscle_cn_ext": float(rng.uniform(0.0, 0.4)),
        "muscle_f_flex": float(rng.uniform(0.0, 0.02)),
        "muscle_f_ext": float(rng.uniform(0.0, 0.02)),
        "q0": float(np.pi / 2 + rng.uniform(-0.4, 0.4)),
        "w0": float(rng.uniform(-2.0, 2.0)),
    }


def run_pair(
    i_flex: float,
    i_ext: float,
    seed: int,
    duration_ms: float,
    noise_percent: float = NOISE_PERCENT,
    ic_noise_std: float = 0.5,
    basin: dict[str, float | int] | None = None,
) -> dict[str, Any]:
    def current_fn(t_ms: float) -> tuple[float, float]:
        del t_ms
        return float(i_flex), float(i_ext)

    return run_current_pair(
        current_fn=current_fn,
        seed=seed,
        duration_ms=duration_ms,
        noise_percent=noise_percent,
        ic_noise_std=ic_noise_std,
        basin=basin,
        i_flex_nominal=float(i_flex),
        i_ext_nominal=float(i_ext),
    )


def run_current_pair(
    current_fn: CurrentFn,
    seed: int,
    duration_ms: float,
    noise_percent: float = NOISE_PERCENT,
    ic_noise_std: float = 0.5,
    basin: dict[str, float | int] | None = None,
    i_flex_nominal: float | None = None,
    i_ext_nominal: float | None = None,
) -> dict[str, Any]:
    np.random.seed(int(seed))
    n_steps = int(round(duration_ms / DT))
    t = np.arange(n_steps) * DT
    i_flex = np.zeros(n_steps)
    i_ext = np.zeros(n_steps)
    f_flex = np.zeros(n_steps)
    f_ext = np.zeros(n_steps)
    v_flex = np.zeros(n_steps)
    v_ext = np.zeros(n_steps)
    system = build_fullsys(seed=int(seed), disabled=None, ic_noise_std=ic_noise_std)
    if basin is not None:
        apply_basin_state(system, basin)
    for i in range(n_steps):
        if_val, ie_val = current_fn(float(t[i]))
        system.step(DT, Iapp=_iapp(if_val, ie_val, noise_percent))
        i_flex[i] = if_val
        i_ext[i] = ie_val
        f_flex[i] = system.F_flex
        f_ext[i] = system.F_ext
        v_flex[i] = system.V[CPG_N_FLEX_IDX]
        v_ext[i] = system.V[CPG_N_EXT_IDX]
    return {
        "t_ms": t,
        "I_flex": i_flex,
        "I_ext": i_ext,
        "F_flex": f_flex,
        "F_ext": f_ext,
        "V_cpg_flex": v_flex,
        "V_cpg_ext": v_ext,
        "seed": int(seed),
        "duration_ms": float(duration_ms),
        "dt_ms": float(DT),
        "i_flex_nominal": i_flex_nominal,
        "i_ext_nominal": i_ext_nominal,
    }


def window_slice(
    result: dict[str, Any],
    t0_ms: float,
    t1_ms: float,
) -> dict[str, np.ndarray]:
    t = np.asarray(result["t_ms"], dtype=float)
    mask = (t >= t0_ms) & (t < t1_ms)
    return {
        "t_ms": t[mask],
        "F_flex": np.asarray(result["F_flex"], dtype=float)[mask],
        "F_ext": np.asarray(result["F_ext"], dtype=float)[mask],
        "V_cpg_flex": np.asarray(result["V_cpg_flex"], dtype=float)[mask],
        "V_cpg_ext": np.asarray(result["V_cpg_ext"], dtype=float)[mask],
        "I_flex": np.asarray(result["I_flex"], dtype=float)[mask],
        "I_ext": np.asarray(result["I_ext"], dtype=float)[mask],
    }
