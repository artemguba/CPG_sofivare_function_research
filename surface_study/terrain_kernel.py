"""Article 1 force and limb integration with joint perturbations and afferent recording.

Adapted from the paired surface-torque study supplied with the manuscript.
"""
import numpy as np
from numba import njit
from experiment.article1_muscle.model import G, MN_EXT, MN_FLEX, V_PEAK, _np_rowsum


@njit(cache=True)
def _kernel(dt, pulse, iflex, iext, mext, damping, rec_every, a, b, c, d, W, tau, Qapp, Qaff, mus, limb, V, U, Vp, Up, Isyn, out, mst, qw, aff):
    n_steps = iflex.shape[0]
    n_rec = n_steps // rec_every
    N = V.shape[0]
    Ff = np.zeros(n_rec)
    Fe = np.zeros(n_rec)
    Q = np.zeros(n_rec)
    Ww = np.zeros(n_rec)
    Torque = np.zeros(n_rec)
    Afferents = np.zeros((n_rec, 6))
    spk = np.zeros(N)
    m_l, ls, b_l, a1, a2, s_m, J, L_th, F_th = limb[0], limb[1], limb[2], limb[3], limb[4], limb[5], limb[6], limb[7], limb[8]
    iapp = np.zeros(4)
    I_in = np.zeros(N)
    dV = np.zeros(N)
    dU = np.zeros(N)
    q_p, w_p = qw[0], qw[1]
    Cn_f, F_f, x_f = mst[0, 0], mst[0, 1], mst[0, 2]
    Cn_e, F_e, x_e = mst[1, 0], mst[1, 1], mst[1, 2]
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
        torque = mext[k] - damping[k] * w_p
        M = s_m * F_f * h_f - s_m * F_e * h_e + torque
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
        if (k + 1) % rec_every == 0:
            r = (k + 1) // rec_every - 1
            Ff[r] = F_f
            Fe[r] = F_e
            Q[r] = q_p
            Ww[r] = w_p
            Torque[r] = torque
            Afferents[r, :] = aff
            spk[:] = 0.0
    mst[0, 0], mst[0, 1], mst[0, 2] = Cn_f, F_f, x_f
    mst[1, 0], mst[1, 1], mst[1, 2] = Cn_e, F_e, x_e
    qw[0], qw[1] = q_p, w_p
    return Ff, Fe, Q, Ww, Torque, Afferents
