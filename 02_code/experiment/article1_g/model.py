"""Extended kernel: s(t) on two half-centre weights, optional afferent gain and hinge stop.

Default arguments reproduce article1_muscle.model.simulate (scheme=fixed, s=1, afferents on, free limb).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numba import njit

from experiment.article1_g.common import (
    CPG_N_EXT,
    CPG_N_FLEX,
    DT_REF_MS,
    I_MAX,
    I_MIN,
    NOISE_PERCENT,
    Q_MAX,
    Q_MIN,
    W_EXT_TO_FLEX,
    W_FLEX_TO_EXT,
)
from experiment.article1_muscle.model import (
    CHUNK_STEPS,
    MN_EXT,
    MN_FLEX,
    V_PEAK,
    Segment,
    _apply_ic,
    _np_rowsum,
    currents_at,
    extract,
)
from experiment.fullsys import build_fullsys

G = 9.81


@njit(cache=True)
def _kernel_g(
    dt, pulse, iflex, iext, mext, rec_every, s_scale, w_f2e, w_e2f, aff_gain, q_min, q_max, constrain,
    a, b, c, d, W, tau, Qapp, Qaff, mus, limb, V, U, Vp, Up, Isyn, out, mst, qw, aff,
):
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
    Sr = np.zeros(n_rec)
    W71 = np.zeros(n_rec)
    W17 = np.zeros(n_rec)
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
    i_flex_n, i_ext_n = CPG_N_FLEX, CPG_N_EXT
    for k in range(n_steps):
        sk = s_scale[k]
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
            I_in[i] = s1 + aff_gain * s2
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
                wij = W[i, j]
                if i == i_ext_n and j == i_flex_n:
                    wij = w_f2e * sk
                elif i == i_flex_n and j == i_ext_n:
                    wij = w_e2f * sk
                Isyn[i, j] += dt * (-Isyn[i, j] * tau[i, j] + wij * out[j])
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
        if constrain:
            if q_new < q_min:
                q_new = q_min
                w_new = 0.0
            elif q_new > q_max:
                q_new = q_max
                w_new = 0.0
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
            Sr[r] = sk
            W71[r] = w_f2e * sk
            W17[r] = w_e2f * sk
            for i in range(N):
                Vr[r, i] = V[i]
            acc_uf = 0.0
            acc_ue = 0.0
            acc_sf = 0.0
            acc_se = 0.0
    mst[0, 0], mst[0, 1], mst[0, 2] = Cn_f, F_f, x_f
    mst[1, 0], mst[1, 1], mst[1, 2] = Cn_e, F_e, x_e
    qw[0], qw[1] = q_p, w_p
    return Ff, Fe, Cf, Ce, Xf, Xe, Uf, Ue, Sf, Se, If, Ie, Q, Sr, W71, W17, Vr, spk


def s_schedule(levels: Sequence[tuple[float, float]], t_end: float, n_steps: int, dt: float) -> np.ndarray:
    """levels: (t_start_ms, s) held until the next start."""
    t = np.arange(n_steps) * dt
    out = np.ones(n_steps)
    lv = sorted(levels, key=lambda x: x[0])
    for k, (t0, s) in enumerate(lv):
        t1 = lv[k + 1][0] if k + 1 < len(lv) else t_end + 1.0
        out[(t >= t0 - 1e-9) & (t < t1 - 1e-9)] = float(s)
    return out


def simulate_g(
    segments: Sequence[Segment],
    duration_ms: float,
    noise_seed: int,
    dt_ms: float = 0.025,
    scheme: str = "fixed",
    noise_percent: float = NOISE_PERCENT,
    ic_id: int | None = None,
    rec_dt_ms: float = 4.0,
    s_levels: Sequence[tuple[float, float]] = ((0.0, 1.0),),
    aff_gain: float = 1.0,
    constrain_limb: bool = False,
    q_min: float = Q_MIN,
    q_max: float = Q_MAX,
    torque_pulses: Sequence[tuple[float, float, float]] = (),
    snapshot_steps: Sequence[int] = (),
) -> dict[str, Any]:
    dt = float(dt_ms)
    np.random.seed(int(noise_seed))
    system = build_fullsys(seed=int(noise_seed), disabled=None, ic_noise_std=0.5)
    ex = extract(system)
    p, s = ex["params"], ex["state"]
    n_steps = int(round(duration_ms / dt))
    if ic_id is not None:
        _apply_ic(p, s, int(ic_id))
    scale = 1.0 if scheme == "legacy" else np.sqrt(DT_REF_MS / dt)
    pulse = V_PEAK if scheme == "legacy" else V_PEAK * DT_REF_MS / dt
    rec_every = max(1, int(round(rec_dt_ms / dt)))
    chunk = max(rec_every, (CHUNK_STEPS // rec_every) * rec_every)
    state = [s["V"].copy(), s["U"].copy(), s["Vp"].copy(), s["Up"].copy(), s["Isyn"].copy(), s["out"].copy(), s["mus_state"].copy(), s["qw"].copy(), s["aff"].copy()]
    s_all = s_schedule(s_levels, duration_ms, n_steps, dt)
    keys = (
        "F_flex", "F_ext", "Cn_flex", "Cn_ext", "x_flex", "x_ext", "u_charge_flex", "u_charge_ext",
        "mn_spk_flex", "mn_spk_ext", "I_flex", "I_ext", "q", "s", "W71", "W17", "V", "spike_count",
    )
    parts: dict[str, list] = {k: [] for k in keys}
    snaps = []
    for k0 in range(0, n_steps, chunk):
        n = min(chunk, n_steps - k0)
        z = np.random.normal(size=(n, 2))
        t = (k0 + np.arange(n)) * dt
        i_f, i_e = currents_at(segments, t)
        mext = np.zeros(n)
        for t0, t1, mv in torque_pulses:
            mext[(t >= t0) & (t < t1)] += mv
        sf = np.maximum(np.abs(i_f), 1.0) * noise_percent
        se = np.maximum(np.abs(i_e), 1.0) * noise_percent
        if scheme != "legacy":
            sf, se = sf * scale, se * scale
        nf = i_f + (0.0 + sf * z[:, 0])
        ne = i_e + (0.0 + se * z[:, 1])
        out = _kernel_g(
            dt, pulse, nf, ne, mext, rec_every, s_all[k0 : k0 + n],
            float(W_FLEX_TO_EXT), float(W_EXT_TO_FLEX), float(aff_gain),
            float(q_min), float(q_max), 1 if constrain_limb else 0,
            p["a"], p["b"], p["c"], p["d"], p["W"], p["tau"], p["Qapp"], p["Qaff"], p["mus"], p["limb"], *state,
        )
        for key, v in zip(keys, out):
            parts[key].append(v)
        for step in snapshot_steps:
            if k0 <= step < k0 + n:
                snaps.append(
                    {
                        "step": int(step),
                        "t_ms": float(step * dt),
                        "s": float(s_all[step]),
                        "V": state[0].copy(),
                        "q": float(state[7][0]),
                        "F_flex": float(state[6][0, 1]),
                        "F_ext": float(state[6][1, 1]),
                        "W71": float(W_FLEX_TO_EXT) * float(s_all[step]),
                        "W17": float(W_EXT_TO_FLEX) * float(s_all[step]),
                    }
                )
    rec = {k: np.concatenate(v) if k != "spike_count" else np.sum(v, axis=0) for k, v in parts.items()}
    rec_step = rec_every * dt
    rec["t_ms"] = (np.arange(rec["F_flex"].shape[0]) + 1) * rec_step
    rec.update(
        {
            "dt_ms": dt,
            "rec_dt_ms": rec_step,
            "scheme": scheme,
            "noise_seed": int(noise_seed),
            "s_levels": list(s_levels),
            "aff_gain": float(aff_gain),
            "constrain_limb": bool(constrain_limb),
            "W_base": np.array(p["W"], dtype=float),
            "snapshots": snaps,
        }
    )
    return rec


def static_g(i_flex: float, i_ext: float, noise_seed: int, s: float = 1.0, duration_ms: float = 10_000.0, **kw) -> dict[str, Any]:
    return simulate_g(
        [Segment(0.0, duration_ms, i_flex, i_flex, i_ext, i_ext)],
        duration_ms,
        noise_seed,
        s_levels=((0.0, float(s)),),
        **kw,
    )


def applied_W(W_base: np.ndarray, s: float) -> np.ndarray:
    W = np.array(W_base, dtype=float, copy=True)
    W[CPG_N_EXT, CPG_N_FLEX] = W_FLEX_TO_EXT * s
    W[CPG_N_FLEX, CPG_N_EXT] = W_EXT_TO_FLEX * s
    return W
