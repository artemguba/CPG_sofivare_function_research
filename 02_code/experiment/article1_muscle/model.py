"""Rybak half-centre network + two adapted muscles + 1-DOF limb as one compiled kernel.

Parameters and initial state are taken from the SpikingNN objects built by
``experiment.fullsys.build_fullsys``; the update order replicates
``Net_Limb_connect.step`` exactly. ``scheme="legacy"`` reproduces SpikingNN
(spike = V_peak for one step, per-step noise with fixed sigma).
``scheme="fixed"`` keeps the per-spike charge V_peak*DT_REF and the white-noise
intensity of the calibrated dt = DT_REF model independent of dt.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numba import njit

from experiment.article1_muscle.common import DT_REF_MS, I_MAX, I_MIN, NOISE_PERCENT
from experiment.fullsys import build_fullsys
from experiment.network_config import NEURON_NAMES

MN_FLEX = NEURON_NAMES.index("MN_Flex")
MN_EXT = NEURON_NAMES.index("MN_Ext")
V_PEAK = 30.0
G = 9.81


@dataclass
class Segment:
    """Piecewise-linear current on [t0, t1) ms; flex/ext ramps from *_0 to *_1."""

    t0: float
    t1: float
    if0: float
    if1: float
    ie0: float
    ie1: float


def step_schedule(levels: Sequence[tuple[float, float, float]], t_end: float) -> list[Segment]:
    """levels: (t_start_ms, I_flex, I_ext) constant until the next start."""
    segs = []
    lv = sorted(levels, key=lambda x: x[0])
    for k, (t0, a, b) in enumerate(lv):
        t1 = lv[k + 1][0] if k + 1 < len(lv) else t_end
        if t1 > t0:
            segs.append(Segment(float(t0), float(t1), float(a), float(a), float(b), float(b)))
    return segs


CHUNK_STEPS = 400_000


def currents_from_segments(segs: Sequence[Segment], n_steps: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
    return currents_at(segs, np.arange(n_steps) * dt)


def currents_at(
    segs: Sequence[Segment],
    t: np.ndarray,
    i_min: float = I_MIN,
    i_max: float = I_MAX,
) -> tuple[np.ndarray, np.ndarray]:
    n_steps = t.size
    i_f = np.zeros(n_steps)
    i_e = np.zeros(n_steps)
    for s in segs:
        m = (t >= s.t0 - 1e-9) & (t < s.t1 - 1e-9)
        if not np.any(m):
            continue
        frac = (t[m] - s.t0) / max(s.t1 - s.t0, 1e-12)
        i_f[m] = s.if0 + frac * (s.if1 - s.if0)
        i_e[m] = s.ie0 + frac * (s.ie1 - s.ie0)
    return np.clip(i_f, i_min, i_max), np.clip(i_e, i_min, i_max)


def extract(system: Any) -> dict[str, Any]:
    net = system.net
    lim = system.Limb
    pend = lim.Limb
    fl, ex = lim.Flexor, lim.Extensor
    p = {
        "a": np.array(net.a, dtype=float),
        "b": np.array(net.b, dtype=float),
        "c": np.array(net.c, dtype=float),
        "d": np.array(net.d, dtype=float),
        "W": np.array(net.W, dtype=float),
        "tau": np.array(net.tau_syn, dtype=float),
        "Qapp": np.array(net.Q_app, dtype=float),
        "Qaff": np.array(net.Q_aff, dtype=float),
        "mus": np.array(
            [
                [fl.w, fl.A, fl.N, fl.tau_c, fl.tau_1, fl.m, fl.k],
                [ex.w, ex.A, ex.N, ex.tau_c, ex.tau_1, ex.m, ex.k],
            ],
            dtype=float,
        ),
        "limb": np.array(
            [pend.m, pend.ls, pend.b, pend.a1, pend.a2, pend.moment_scale, pend.J, lim.Afferents.L_th, lim.Afferents.F_th],
            dtype=float,
        ),
    }
    s = {
        "V": np.array(net.V, dtype=float),
        "U": np.array(net.U, dtype=float),
        "Vp": np.array(net.V_prev, dtype=float),
        "Up": np.array(net.U_prev, dtype=float),
        "Isyn": np.array(net.I_syn, dtype=float),
        "out": np.array(net.output, dtype=float),
        "mus_state": np.array([[fl.Cn_prev, fl.F_prev, fl.x], [ex.Cn_prev, ex.F_prev, ex.x]], dtype=float),
        "qw": np.array([pend.q_prev, pend.w_prev], dtype=float),
        "aff": np.array(lim.output, dtype=float),
    }
    return {"params": p, "state": s}


@njit(cache=True)
def _np_rowsum(A, i, n):
    """numpy pairwise_sum order for 8 <= n < 128 (bit-identical to np.sum(axis=1))."""
    if n < 8:
        s = 0.0
        for j in range(n):
            s += A[i, j]
        return s
    r0, r1, r2, r3 = A[i, 0], A[i, 1], A[i, 2], A[i, 3]
    r4, r5, r6, r7 = A[i, 4], A[i, 5], A[i, 6], A[i, 7]
    m = n - n % 8
    for j in range(8, m, 8):
        r0 += A[i, j]
        r1 += A[i, j + 1]
        r2 += A[i, j + 2]
        r3 += A[i, j + 3]
        r4 += A[i, j + 4]
        r5 += A[i, j + 5]
        r6 += A[i, j + 6]
        r7 += A[i, j + 7]
    s = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    for j in range(m, n):
        s += A[i, j]
    return s


@njit(cache=True)
def _kernel(dt, pulse, iflex, iext, mext, rec_every, a, b, c, d, W, tau, Qapp, Qaff, mus, limb, V, U, Vp, Up, Isyn, out, mst, qw, aff):
    n_steps = iflex.shape[0]
    n_rec = n_steps // rec_every
    N = V.shape[0]
    Ff = np.zeros(n_rec)
    Fe = np.zeros(n_rec)
    Cf = np.zeros(n_rec)
    Ce = np.zeros(n_rec)
    Xf = np.zeros(n_rec)
    Xe = np.zeros(n_rec)
    Uf = np.zeros(n_rec)
    Ue = np.zeros(n_rec)
    Sf = np.zeros(n_rec)
    Se = np.zeros(n_rec)
    If = np.zeros(n_rec)
    Ie = np.zeros(n_rec)
    Q = np.zeros(n_rec)
    Vr = np.zeros((n_rec, N))
    spk = np.zeros(N)
    m_l, ls, b_l, a1, a2, s_m, J, L_th, F_th = limb[0], limb[1], limb[2], limb[3], limb[4], limb[5], limb[6], limb[7], limb[8]
    iapp = np.zeros(4)
    I_in = np.zeros(N)
    dV = np.zeros(N)
    dU = np.zeros(N)
    q_p, w_p = qw[0], qw[1]
    Cn_f, F_f, x_f = mst[0, 0], mst[0, 1], mst[0, 2]
    Cn_e, F_e, x_e = mst[1, 0], mst[1, 1], mst[1, 2]
    acc_uf = 0.0
    acc_ue = 0.0
    acc_sf = 0.0
    acc_se = 0.0
    for k in range(n_steps):
        iapp[0] = iflex[k]
        iapp[1] = iflex[k]
        iapp[2] = iext[k]
        iapp[3] = iext[k]
        for i in range(N):
            s1 = 0.0
            for j in range(4):
                s1 += Qapp[i, j] * iapp[j]
            s2 = 0.0
            for j in range(6):
                s2 += Qaff[i, j] * aff[j]
            I_in[i] = s1 + s2
        for i in range(N):
            ssum = _np_rowsum(Isyn, i, N)
            dV[i] = 0.04 * (Vp[i] * Vp[i]) + 5.0 * Vp[i] + 140.0 - Up[i] + I_in[i] + ssum
            dU[i] = a[i] * (b[i] * Vp[i] - Up[i])
        for i in range(N):
            if Vp[i] >= V_PEAK:
                V[i] = c[i]
                U[i] = U[i] + d[i]
            else:
                V[i] = Vp[i] + dt * dV[i]
                U[i] = Up[i] + dt * dU[i]
        for i in range(N):
            for j in range(N):
                Isyn[i, j] += dt * (-Isyn[i, j] * tau[i, j] + W[i, j] * out[j])
        for i in range(N):
            if V[i] >= V_PEAK:
                Vp[i] = V_PEAK + 1.0
                out[i] = pulse
                spk[i] += 1.0
            else:
                Vp[i] = V[i]
                out[i] = 0.0
            Up[i] = U[i]
        uf = out[MN_FLEX]
        ue = out[MN_EXT]
        Cn_f = Cn_f + dt * (mus[0, 0] * uf - Cn_f * mus[0, 3])
        x_f = Cn_f ** mus[0, 5] / (Cn_f ** mus[0, 5] + mus[0, 6] ** mus[0, 5])
        F_f = F_f + dt * (mus[0, 1] * mus[0, 2] * x_f - F_f * mus[0, 4])
        Cn_e = Cn_e + dt * (mus[1, 0] * ue - Cn_e * mus[1, 3])
        x_e = Cn_e ** mus[1, 5] / (Cn_e ** mus[1, 5] + mus[1, 6] ** mus[1, 5])
        F_e = F_e + dt * (mus[1, 1] * mus[1, 2] * x_e - F_e * mus[1, 4])
        q = q_p
        L_f = np.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * np.cos(q))
        L_e = np.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * np.cos(np.pi - q))
        h_f = a1 * a2 * np.sin(q) / L_f
        h_e = a1 * a2 * np.sin(np.pi - q) / L_e
        M = s_m * F_f * h_f - s_m * F_e * h_e + mext[k]
        w_new = w_p + 0.001 * dt * (0.5 * G * m_l * ls * np.cos(q_p) - b_l * w_p + M) / J
        q_new = q_p + 0.001 * dt * w_p
        q_p = q_new
        w_p = w_new
        L_f = np.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * np.cos(q_p))
        L_e = np.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * np.cos(np.pi - q_p))
        v_f = a1 * a2 * np.sin(q_p) / L_f * w_p
        v_e = -a1 * a2 * np.sin(np.pi - q_p) / L_e * w_p
        aff[0] = v_f / L_th if v_f >= 0.0 else 0.0
        aff[1] = (L_f - L_th) / L_th if L_f >= L_th else 0.0
        aff[2] = (F_f - F_th) / F_th if F_f >= F_th else 0.0
        aff[3] = v_e / L_th if v_e >= 0.0 else 0.0
        aff[4] = (L_e - L_th) / L_th if L_e >= L_th else 0.0
        aff[5] = (F_e - F_th) / F_th if F_e >= F_th else 0.0
        acc_uf += uf * dt
        acc_ue += ue * dt
        if uf > 0.0:
            acc_sf += 1.0
        if ue > 0.0:
            acc_se += 1.0
        if (k + 1) % rec_every == 0:
            r = (k + 1) // rec_every - 1
            Ff[r] = F_f
            Fe[r] = F_e
            Cf[r] = Cn_f
            Ce[r] = Cn_e
            Xf[r] = x_f
            Xe[r] = x_e
            Uf[r] = acc_uf
            Ue[r] = acc_ue
            Sf[r] = acc_sf
            Se[r] = acc_se
            If[r] = iflex[k]
            Ie[r] = iext[k]
            Q[r] = q_p
            for i in range(N):
                Vr[r, i] = V[i]
            acc_uf = 0.0
            acc_ue = 0.0
            acc_sf = 0.0
            acc_se = 0.0
    mst[0, 0], mst[0, 1], mst[0, 2] = Cn_f, F_f, x_f
    mst[1, 0], mst[1, 1], mst[1, 2] = Cn_e, F_e, x_e
    qw[0], qw[1] = q_p, w_p
    return Ff, Fe, Cf, Ce, Xf, Xe, Uf, Ue, Sf, Se, If, Ie, Q, Vr, spk


IC_FAMILIES = (
    {"v_std": 0.5, "phase_bias_mV": 0.0, "u_scale": 1.0},
    {"v_std": 2.0, "phase_bias_mV": 0.0, "u_scale": 1.0},
    {"v_std": 0.8, "phase_bias_mV": 15.0, "u_scale": 0.6},
    {"v_std": 0.8, "phase_bias_mV": -15.0, "u_scale": 1.4},
    {"v_std": 1.2, "phase_bias_mV": 8.0, "u_scale": 1.0},
)


def ic_spec(ic_id: int) -> dict[str, float]:
    rng = np.random.default_rng(int(ic_id) + 17_000_000)
    fam = IC_FAMILIES[int(ic_id) % len(IC_FAMILIES)]
    return {
        "ic_id": int(ic_id),
        "family": int(ic_id) % len(IC_FAMILIES),
        **fam,
        "syn_std": float(rng.uniform(0.0, 0.4)),
        "cn_flex": float(rng.uniform(0.0, 0.4)),
        "cn_ext": float(rng.uniform(0.0, 0.4)),
        "f_flex": float(rng.uniform(0.0, 0.02)),
        "f_ext": float(rng.uniform(0.0, 0.02)),
        "q0": float(np.pi / 2 + rng.uniform(-0.4, 0.4)),
        "w0": float(rng.uniform(-2.0, 2.0)),
    }


def _apply_ic(p: dict, s: dict, ic_id: int) -> None:
    spec = ic_spec(ic_id)
    rng = np.random.default_rng(int(ic_id))
    n = s["V"].shape[0]
    v = rng.normal(0.0, spec["v_std"], n)
    v[: n // 2] += spec["phase_bias_mV"]
    v[n // 2 :] -= spec["phase_bias_mV"]
    s["V"] = p["c"] + v
    s["Vp"] = s["V"].copy()
    s["U"] = p["c"] * p["b"] * spec["u_scale"]
    s["Up"] = s["U"].copy()
    s["Isyn"] = rng.normal(0.0, spec["syn_std"], size=s["Isyn"].shape)
    s["out"] = np.zeros(n)
    s["mus_state"] = np.array([[spec["cn_flex"], spec["f_flex"], 0.0], [spec["cn_ext"], spec["f_ext"], 0.0]])
    s["qw"] = np.array([spec["q0"], spec["w0"]])


def simulate(
    segments: Sequence[Segment],
    duration_ms: float,
    noise_seed: int,
    dt_ms: float = DT_REF_MS,
    scheme: str = "fixed",
    noise_percent: float = NOISE_PERCENT,
    ic_id: int | None = None,
    rec_dt_ms: float = 1.0,
    weight_scale: float = 1.0,
    torque_pulses: Sequence[tuple[float, float, float]] = (),
    current_pulses: Sequence[tuple[float, float, float, float]] = (),
    i_min: float = I_MIN,
    i_max: float = I_MAX,
    noise_sigma: float | tuple[float, float] | None = None,
    noise_segments: Sequence[tuple[float, float | None, float | None]] = (),
) -> dict[str, Any]:
    """Run one realization. Returns records sampled every ``rec_dt_ms`` (F, C_n, x, MN charge, I).

    torque_pulses: (t0_ms, t1_ms, M N·m) external joint torque.
    current_pulses: (t0_ms, t1_ms, dI_flex, dI_ext) added to the nominal currents (before clipping).
    i_min, i_max: driver clip on applied current. Default [0, 20] is the 5 Oct protocol
    domain, not a neuron parameter. Callers that must apply currents beyond 20 pass a
    higher ``i_max``; ODEs and synapses are unchanged.
    noise_sigma: if set, absolute per-step noise SD (before scheme scaling), independent of |I|.
    A pair (sf, se) sets the two channels separately. Default None keeps
    σ = noise_percent · max(|I|, 1) per channel.
    noise_segments: piecewise (t0_ms, sf, se); sf/se None means relative-to-|I| on that piece.
    """
    dt = float(dt_ms)
    np.random.seed(int(noise_seed))
    system = build_fullsys(seed=int(noise_seed), disabled=None, ic_noise_std=0.5)
    ex = extract(system)
    p, s = ex["params"], ex["state"]
    if weight_scale != 1.0:
        p["W"] = p["W"] * float(weight_scale)
    n_steps = int(round(duration_ms / dt))
    if ic_id is not None:
        _apply_ic(p, s, int(ic_id))
    scale = 1.0 if scheme == "legacy" else np.sqrt(DT_REF_MS / dt)
    pulse = V_PEAK if scheme == "legacy" else V_PEAK * DT_REF_MS / dt
    rec_every = max(1, int(round(rec_dt_ms / dt)))
    chunk = max(rec_every, (CHUNK_STEPS // rec_every) * rec_every)
    state = [s["V"].copy(), s["U"].copy(), s["Vp"].copy(), s["Up"].copy(), s["Isyn"].copy(), s["out"].copy(), s["mus_state"].copy(), s["qw"].copy(), s["aff"].copy()]
    keys = ("F_flex", "F_ext", "Cn_flex", "Cn_ext", "x_flex", "x_ext", "u_charge_flex", "u_charge_ext", "mn_spk_flex", "mn_spk_ext", "I_flex", "I_ext", "q", "V", "spike_count")
    parts: dict[str, list] = {k: [] for k in keys}
    for k0 in range(0, n_steps, chunk):
        n = min(chunk, n_steps - k0)
        z = np.random.normal(size=(n, 2))
        t = (k0 + np.arange(n)) * dt
        i_f, i_e = currents_at(segments, t, i_min=i_min, i_max=i_max)
        for t0, t1, dfl, dex in current_pulses:
            m = (t >= t0) & (t < t1)
            i_f[m] = np.clip(i_f[m] + dfl, i_min, i_max)
            i_e[m] = np.clip(i_e[m] + dex, i_min, i_max)
        mext = np.zeros(n)
        for t0, t1, mv in torque_pulses:
            mext[(t >= t0) & (t < t1)] += mv
        if noise_segments:
            sf = np.empty(n)
            se = np.empty(n)
            segs = list(noise_segments)
            for i, (t0, a, b) in enumerate(segs):
                t1 = segs[i + 1][0] if i + 1 < len(segs) else (t[-1] + dt + 1.0)
                m = (t >= t0 - 1e-12) & (t < t1 - 1e-12)
                if a is None or b is None:
                    sf[m] = np.maximum(np.abs(i_f[m]), 1.0) * noise_percent
                    se[m] = np.maximum(np.abs(i_e[m]), 1.0) * noise_percent
                else:
                    sf[m] = float(a)
                    se[m] = float(b)
        elif noise_sigma is None:
            sf = np.maximum(np.abs(i_f), 1.0) * noise_percent
            se = np.maximum(np.abs(i_e), 1.0) * noise_percent
        elif isinstance(noise_sigma, (tuple, list)):
            sf = np.full(n, float(noise_sigma[0]))
            se = np.full(n, float(noise_sigma[1]))
        else:
            sf = np.full(n, float(noise_sigma))
            se = np.full(n, float(noise_sigma))
        if scheme != "legacy":
            sf, se = sf * scale, se * scale
        nf = i_f + (0.0 + sf * z[:, 0])
        ne = i_e + (0.0 + se * z[:, 1])
        out = _kernel(dt, pulse, nf, ne, mext, rec_every, p["a"], p["b"], p["c"], p["d"], p["W"], p["tau"], p["Qapp"], p["Qaff"], p["mus"], p["limb"], *state)
        for key, v in zip(keys, out):
            parts[key].append(v)
    rec = {k: np.concatenate(v) if k != "spike_count" else np.sum(v, axis=0) for k, v in parts.items()}
    rec_step = rec_every * dt
    rec["t_ms"] = (np.arange(rec["F_flex"].shape[0]) + 1) * rec_step
    rec.update(
        {
            "dt_ms": dt,
            "rec_dt_ms": rec_step,
            "scheme": scheme,
            "noise_seed": int(noise_seed),
            "noise_percent": float(noise_percent),
            "noise_sigma": None if noise_sigma is None else (tuple(float(x) for x in noise_sigma) if isinstance(noise_sigma, (tuple, list)) else float(noise_sigma)),
            "noise_law": (
                "segmented" if noise_segments else (
                    "off" if (noise_percent == 0.0 and noise_sigma is None)
                    else ("absolute_pair" if noise_sigma is not None else "relative")
                )
            ),
            "ic_id": None if ic_id is None else int(ic_id),
            "duration_ms": float(duration_ms),
            "i_min": float(i_min),
            "i_max": float(i_max),
        }
    )
    return rec


def static(i_flex: float, i_ext: float, noise_seed: int, duration_ms: float = 10_000.0, **kw) -> dict[str, Any]:
    return simulate([Segment(0.0, duration_ms, i_flex, i_flex, i_ext, i_ext)], duration_ms, noise_seed, **kw)
