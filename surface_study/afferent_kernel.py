"""Numerical kernel for additive surface input through afferent channels."""
import numpy as np
from numba import njit
from experiment.article1_muscle.model import G, MN_EXT, MN_FLEX, V_PEAK, _np_rowsum


@njit(cache=True)
def integrate(dt, pulse, iflex, iext, surface, channel, feedback, rec_every, a, b, c, d, W, tau, Qapp, Qaff, syn_ptr, syn_col, mus, limb, V, U, Vp, Up, Isyn, out, mst, qw, aff):
    n_steps = iflex.shape[0]
    n_rec = n_steps // rec_every
    N = V.shape[0]
    Ff = np.zeros(n_rec)
    Fe = np.zeros(n_rec)
    Q = np.zeros(n_rec)
    Ww = np.zeros(n_rec)
    Afferents = np.zeros((n_rec, 6))
    m_l, ls, b_l, a1, a2, s_m, J, L_th, F_th = limb[0], limb[1], limb[2], limb[3], limb[4], limb[5], limb[6], limb[7], limb[8]
    q_min = limb[9] if limb.size == 11 else -np.inf
    q_max = limb[10] if limb.size == 11 else np.inf
    dV = np.zeros(N)
    dU = np.zeros(N)
    q_p, w_p = qw[0], qw[1]
    Cn_f, F_f, x_f = mst[0, 0], mst[0, 1], mst[0, 2]
    Cn_e, F_e, x_e = mst[1, 0], mst[1, 1], mst[1, 2]
    k_f = mus[0, 6] ** mus[0, 5]
    k_e = mus[1, 6] ** mus[1, 5]
    L_f = np.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * np.cos(q_p))
    L_e = np.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * np.cos(np.pi - q_p))
    h_f = a1 * a2 * np.sin(q_p) / L_f
    h_e = a1 * a2 * np.sin(np.pi - q_p) / L_e
    drive = np.empty(6)
    for k in range(n_steps):
        if feedback:
            for j in range(6):
                drive[j] = aff[j]
            drive[channel] += surface[k // rec_every]
        else:
            surface_value = surface[k // rec_every]
        for i in range(N):
            s1 = Qapp[i, 0] * iflex[k]
            s1 += Qapp[i, 1] * iflex[k]
            s1 += Qapp[i, 2] * iext[k]
            s1 += Qapp[i, 3] * iext[k]
            s2 = 0.0
            if feedback:
                for j in range(6):
                    s2 += Qaff[i, j] * drive[j]
            else:
                s2 = Qaff[i, channel] * surface_value
            ssum = _np_rowsum(Isyn, i, N)
            dV[i] = 0.04 * (Vp[i] * Vp[i]) + 5.0 * Vp[i] + 140.0 - Up[i] + (s1 + s2) + ssum
            dU[i] = a[i] * (b[i] * Vp[i] - Up[i])
        for i in range(N):
            if Vp[i] >= V_PEAK:
                V[i] = c[i]
                U[i] = U[i] + d[i]
            else:
                V[i] = Vp[i] + dt * dV[i]
                U[i] = Up[i] + dt * dU[i]
        for i in range(N):
            for edge in range(syn_ptr[i], syn_ptr[i + 1]):
                j = syn_col[edge]
                Isyn[i, j] += dt * (-Isyn[i, j] * tau[i, j] + W[i, j] * out[j])
        for i in range(N):
            if V[i] >= V_PEAK:
                Vp[i] = V_PEAK + 1.0
                out[i] = pulse
            else:
                Vp[i] = V[i]
                out[i] = 0.0
            Up[i] = U[i]
        uf = out[MN_FLEX]
        ue = out[MN_EXT]
        Cn_f = Cn_f + dt * (mus[0, 0] * uf - Cn_f * mus[0, 3])
        cn_power_f = Cn_f ** mus[0, 5]
        x_f = cn_power_f / (cn_power_f + k_f)
        F_f = F_f + dt * (mus[0, 1] * mus[0, 2] * x_f - F_f * mus[0, 4])
        Cn_e = Cn_e + dt * (mus[1, 0] * ue - Cn_e * mus[1, 3])
        cn_power_e = Cn_e ** mus[1, 5]
        x_e = cn_power_e / (cn_power_e + k_e)
        F_e = F_e + dt * (mus[1, 1] * mus[1, 2] * x_e - F_e * mus[1, 4])
        M = s_m * F_f * h_f - s_m * F_e * h_e
        w_new = w_p + 0.001 * dt * (0.5 * G * m_l * ls * np.cos(q_p) - b_l * w_p + M) / J
        q_new = q_p + 0.001 * dt * w_p
        # A hard stop absorbs outward motion, while inward motion can resume.
        if q_new <= q_min:
            q_new, w_new = q_min, max(0.0, w_new)
        elif q_new >= q_max:
            q_new, w_new = q_max, min(0.0, w_new)
        q_p = q_new
        w_p = w_new
        L_f = np.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * np.cos(q_p))
        L_e = np.sqrt(a1 * a1 + a2 * a2 - 2.0 * a1 * a2 * np.cos(np.pi - q_p))
        h_f = a1 * a2 * np.sin(q_p) / L_f
        h_e = a1 * a2 * np.sin(np.pi - q_p) / L_e
        v_f = h_f * w_p
        v_e = -h_e * w_p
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
            Afferents[r, :] = aff
    mst[0, 0], mst[0, 1], mst[0, 2] = Cn_f, F_f, x_f
    mst[1, 0], mst[1, 1], mst[1, 2] = Cn_e, F_e, x_e
    qw[0], qw[1] = q_p, w_p
    return Ff, Fe, Q, Ww, Afferents
