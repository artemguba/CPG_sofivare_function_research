"""dt-invariant spike impulse, calibrated at the native 0.1 ms Euler step.

Original SpikingNN files are not modified. Patches are bound onto a built system.

Unpatched muscle:
    Cn += dt * (w * u - Cn * tau_c)
    F  += dt * (A N x - F * tau_1)
where u is a one-step pulse of height V_peak. Impulse per spike is therefore
proportional to dt. At dt = 0.05 ms the Hill activation x(Cn) stays below
threshold and force is identically zero while CPG voltages still oscillate.

The patch keeps exponential decay at the true dt and replaces the spike
increment with dt_ref * w * u (and dt_ref * W * output for synapses).
At dt = dt_ref the patched and unpatched updates are identical.
"""
from __future__ import annotations

import types
from typing import Any

import numpy as np

from experiment.article1_muscle.common import DT_REF_MS


def apply_dt_invariant_spikes(system: Any, dt_ref_ms: float = DT_REF_MS) -> Any:
    net = system.net
    dt_ref = float(dt_ref_ms)

    def net_step(self, dt=0.1, Iapp=0, Iaff=0):
        I_in = self.Q_app.dot(Iapp) + self.Q_aff.dot(Iaff)
        dVdt, dUdt = self.run_state(self.U_prev, self.V_prev, self.I_syn, I_in)
        self.V = np.where(self.V_prev >= self.V_peak, self.c, self.V_prev + dt * dVdt)
        self.U = np.where(self.V_prev >= self.V_peak, self.U + self.d, self.U_prev + dt * dUdt)
        self.I_syn = self.I_syn + (-self.I_syn * self.tau_syn) * dt + self.W * self.output * dt_ref
        self.V_prev = np.where(self.V >= self.V_peak, self.V_peak + 1, self.V)
        self.U_prev = self.U
        self.output = np.where(self.V >= self.V_peak, self.V_peak, 0)
        self.V_out = self.P.dot(self.output)

    def bind_muscle(muscle: Any) -> None:
        def step(dt=0.1, u=0):
            muscle.Cn = muscle.Cn_prev + dt * (-muscle.Cn_prev * muscle.tau_c) + dt_ref * muscle.w * u
            den = muscle.Cn**muscle.m + muscle.k**muscle.m
            muscle.x = 0.0 if den == 0 else muscle.Cn**muscle.m / den
            muscle.F = muscle.F_prev + dt * (muscle.A * muscle.N * muscle.x - muscle.F_prev * muscle.tau_1)
            muscle.F_prev = muscle.F
            muscle.Cn_prev = muscle.Cn

        muscle.step = step

    net.step = types.MethodType(net_step, net)
    bind_muscle(system.Limb.Flexor)
    bind_muscle(system.Limb.Extensor)
    system._dt_invariant_spikes = True
    system._dt_ref_ms = dt_ref
    return system


def diagnose_units(system: Any) -> dict[str, Any]:
    flex = system.Limb.Flexor
    tau = np.asarray(system.net.tau_syn, dtype=float)
    max_rate = float(np.max(tau))
    return {
        "muscle_tau_c_stored_is_rate_1_per_ms": True,
        "flexor_tau_c": float(flex.tau_c),
        "flexor_tau_1": float(flex.tau_1),
        "flexor_tau_c_ms": float(1.0 / flex.tau_c) if flex.tau_c else None,
        "flexor_tau_1_ms": float(1.0 / flex.tau_1) if flex.tau_1 else None,
        "flexor_w": float(flex.w),
        "flexor_A": float(flex.A),
        "flexor_N": float(flex.N),
        "flexor_k": float(flex.k),
        "flexor_m": float(flex.m),
        "V_peak": float(getattr(system.net, "V_peak", 30)),
        "synaptic_tau_stored_is_rate_1_per_ms": True,
        "synaptic_rate_min_per_ms": float(np.min(tau)),
        "synaptic_rate_max_per_ms": max_rate,
        "euler_decay_multiplier_1_minus_dt_times_max_rate": {
            "0.05": 1.0 - 0.05 * max_rate,
            "0.1": 1.0 - 0.1 * max_rate,
            "0.2": 1.0 - 0.2 * max_rate,
        },
        "limb_step_multiplies_dt_ms_by_0.001": True,
        "reason_limb_factor": "Pendulum g is 9.81 m/s^2, so the mechanical Euler step converts dt from ms to s.",
        "neuron_and_muscle_time_unit": "ms",
        "noise_model": "Independent Normal(0, max(|I|, 1) * noise_percent) redrawn on every Euler step. It is not a Wiener increment.",
        "integrated_noise_variance_scales_as": "T * dt * sigma^2",
        "convergence_reference": "noise_percent = 0. Finer dt weakens this per-step noise, so noisy runs are not the convergence criterion.",
        "note": "NameNetwork stores synaptic tau as 1/tau_ms. Muscle tau_c and tau_1 are rates in 1/ms. Spike output is a one-step pulse of height V_peak, so an unpatched dt*u update makes the impulse proportional to dt.",
    }
