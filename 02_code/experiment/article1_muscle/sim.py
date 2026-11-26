"""Simulations that return muscle force and the muscle internal state. CPG voltages are recorded only for integrator diagnosis, not for article results."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from experiment.article1_muscle.common import DT_REF_MS, NOISE_PERCENT
from experiment.article1_muscle.integrator import apply_dt_invariant_spikes
from experiment.config import DT
from experiment.fullsys import build_fullsys
from experiment.stimulus import EXT_CHANNELS, FLEX_CHANNELS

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


def ic_spec(ic_id: int) -> dict[str, float | int]:
    rng = np.random.default_rng(int(ic_id) + 17_000_000)
    families = (
        {"v_std": 0.5, "phase_bias_mV": 0.0, "u_scale": 1.0},
        {"v_std": 2.0, "phase_bias_mV": 0.0, "u_scale": 1.0},
        {"v_std": 0.8, "phase_bias_mV": 15.0, "u_scale": 0.6},
        {"v_std": 0.8, "phase_bias_mV": -15.0, "u_scale": 1.4},
        {"v_std": 1.2, "phase_bias_mV": 8.0, "u_scale": 1.0},
    )
    fam = families[int(ic_id) % len(families)]
    return {
        "ic_id": int(ic_id),
        **fam,
        "syn_std": float(rng.uniform(0.0, 0.4)),
        "muscle_cn_flex": float(rng.uniform(0.0, 0.4)),
        "muscle_cn_ext": float(rng.uniform(0.0, 0.4)),
        "muscle_f_flex": float(rng.uniform(0.0, 0.02)),
        "muscle_f_ext": float(rng.uniform(0.0, 0.02)),
        "q0": float(np.pi / 2 + rng.uniform(-0.4, 0.4)),
        "w0": float(rng.uniform(-2.0, 2.0)),
    }


def apply_ic(system: Any, spec: dict[str, float | int]) -> None:
    rng = np.random.default_rng(int(spec["ic_id"]))
    net = system.net
    n = int(net.N)
    v_noise = rng.normal(0.0, float(spec["v_std"]), n)
    bias = float(spec["phase_bias_mV"])
    v_noise[: n // 2] += bias
    v_noise[n // 2 :] -= bias
    net.V = net.c + v_noise
    net.U = (net.c * net.b) * float(spec["u_scale"])
    net.I_syn = rng.normal(0.0, float(spec["syn_std"]), size=net.I_syn.shape)
    net.V_prev = np.array(net.V, copy=True)
    net.U_prev = np.array(net.U, copy=True)
    net.output = np.zeros(n)
    flex = system.Limb.Flexor
    ext = system.Limb.Extensor
    flex.Cn = flex.Cn_prev = float(spec["muscle_cn_flex"])
    ext.Cn = ext.Cn_prev = float(spec["muscle_cn_ext"])
    flex.F = flex.F_prev = float(spec["muscle_f_flex"])
    ext.F = ext.F_prev = float(spec["muscle_f_ext"])
    system.Limb.Limb.set_init_conditions(q0=float(spec["q0"]), w0=float(spec["w0"]))


def run_current_pair(
    current_fn: CurrentFn,
    noise_seed: int,
    duration_ms: float,
    noise_percent: float = NOISE_PERCENT,
    ic_id: int | None = None,
    ic_noise_std: float = 0.5,
    i_flex_nominal: float | None = None,
    i_ext_nominal: float | None = None,
    dt_ms: float | None = None,
    patch_spikes: bool = True,
    record_internal: bool = False,
    subsample_ms: float | None = None,
) -> dict[str, Any]:
    step = float(DT if dt_ms is None else dt_ms)
    np.random.seed(int(noise_seed))
    n_steps = int(round(duration_ms / step))
    keep = 1
    if subsample_ms is not None:
        keep = max(1, int(round(float(subsample_ms) / step)))
    n_keep = (n_steps + keep - 1) // keep
    t = np.zeros(n_keep)
    i_flex = np.zeros(n_keep)
    i_ext = np.zeros(n_keep)
    f_flex = np.zeros(n_keep)
    f_ext = np.zeros(n_keep)
    cn_flex = np.zeros(n_keep) if record_internal else None
    cn_ext = np.zeros(n_keep) if record_internal else None
    x_flex = np.zeros(n_keep) if record_internal else None
    x_ext = np.zeros(n_keep) if record_internal else None
    u_flex = np.zeros(n_keep) if record_internal else None
    u_ext = np.zeros(n_keep) if record_internal else None
    v_flex = np.zeros(n_keep) if record_internal else None
    v_ext = np.zeros(n_keep) if record_internal else None
    system = build_fullsys(seed=int(noise_seed), disabled=None, ic_noise_std=ic_noise_std)
    if patch_spikes:
        apply_dt_invariant_spikes(system, DT_REF_MS)
    if ic_id is not None:
        apply_ic(system, ic_spec(int(ic_id)))
    j = 0
    for i in range(n_steps):
        t_ms = i * step
        if_val, ie_val = current_fn(float(t_ms))
        iapp = _iapp(if_val, ie_val, noise_percent)
        system.step(step, Iapp=iapp)
        if i % keep == 0:
            t[j] = t_ms
            i_flex[j] = if_val
            i_ext[j] = ie_val
            f_flex[j] = system.F_flex
            f_ext[j] = system.F_ext
            if record_internal:
                cn_flex[j] = system.Limb.Flexor.Cn
                cn_ext[j] = system.Limb.Extensor.Cn
                x_flex[j] = system.Limb.Flexor.x
                x_ext[j] = system.Limb.Extensor.x
                vout = getattr(system.net, "V_out", np.zeros(2))
                u_flex[j] = float(vout[0])
                u_ext[j] = float(vout[1])
                v_flex[j] = float(system.V[1])
                v_ext[j] = float(system.V[7])
            j += 1
    out: dict[str, Any] = {
        "t_ms": t[:j],
        "I_flex": i_flex[:j],
        "I_ext": i_ext[:j],
        "F_flex": f_flex[:j],
        "F_ext": f_ext[:j],
        "noise_seed": int(noise_seed),
        "ic_id": None if ic_id is None else int(ic_id),
        "duration_ms": float(duration_ms),
        "dt_ms": float(step),
        "i_flex_nominal": i_flex_nominal,
        "i_ext_nominal": i_ext_nominal,
        "noise_percent": float(noise_percent),
        "patch_spikes": bool(patch_spikes),
        "dt_ref_ms": DT_REF_MS,
    }
    if record_internal:
        out.update(
            {
                "Cn_flex": cn_flex[:j],
                "Cn_ext": cn_ext[:j],
                "x_flex": x_flex[:j],
                "x_ext": x_ext[:j],
                "u_mn_flex": u_flex[:j],
                "u_mn_ext": u_ext[:j],
                "V_cpg_n_flex": v_flex[:j],
                "V_cpg_n_ext": v_ext[:j],
            }
        )
    return out


def run_pair(i_flex: float, i_ext: float, noise_seed: int, duration_ms: float, **kwargs) -> dict[str, Any]:
    dt = kwargs.pop("dt_ms", None)
    return run_current_pair(
        lambda t: (float(i_flex), float(i_ext)),
        noise_seed,
        duration_ms,
        i_flex_nominal=float(i_flex),
        i_ext_nominal=float(i_ext),
        dt_ms=dt,
        **kwargs,
    )


def save_force_csv(result: dict[str, Any], path, columns: tuple[str, ...] | None = None) -> None:
    import pandas as pd

    cols = columns or ("t_ms", "I_flex", "I_ext", "F_flex", "F_ext")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({k: result[k] for k in cols if k in result}).to_csv(path, index=False)


def window_slice(result: dict[str, Any], t0_ms: float, t1_ms: float) -> dict[str, np.ndarray]:
    t = np.asarray(result["t_ms"], dtype=float)
    mask = (t >= t0_ms) & (t < t1_ms)
    keys = ["t_ms", "F_flex", "F_ext", "I_flex", "I_ext"]
    return {k: np.asarray(result[k], dtype=float)[mask] if k != "t_ms" else t[mask] for k in keys}
