"""Full Rybak2002 system: network + limb + muscles (Var_Limb)."""
from __future__ import annotations

import numpy as np
from SpikingNN.core.Izh_net import OneDOFLimb, SimpleAdaptedMuscle, Simple_Afferented_Limb
from SpikingNN.core.Var_Limb import Var_Limb

from experiment.network_wrapper import build_network


def build_fullsys(
    seed: int | None = None,
    disabled: list[str] | None = None,
    weight_overrides: dict[str, float] | None = None,
    ic_noise_std: float = 0.5,
):
    """Build Var_Limb as in TZ calc_meandr_pulse_without_afferents.

    Net_Limb_connect.__init__ re-applies Gaussian IC noise after build_network.
    We re-set initial conditions here so ic_noise_std is the final authority.
    """
    net = build_network(
        seed=seed,
        disabled=disabled,
        input_size=4,
        weight_overrides=weight_overrides,
        ic_noise_std=ic_noise_std,
    )

    flexor = SimpleAdaptedMuscle(w=0.5, N=50)
    extensor = SimpleAdaptedMuscle(w=0.5, N=50)
    flexor.tau_1 = 1 / 21
    flexor.tau_c = 1 / 39
    extensor.tau_1 = 1 / 21
    extensor.tau_c = 1 / 39

    pendulum = OneDOFLimb(
        q0=np.pi / 2, w0=0.0, b=0.01, a1=0.4, a2=0.05, m=0.3, l=0.3,
    )
    limb = Simple_Afferented_Limb(Limb=pendulum, Flexor=flexor, Extensor=extensor)
    system = Var_Limb(Network=net, Limb=limb)
    system.set_afferents_by_names("Ia_Flex", "Ia_IN_Flex", 10)
    system.set_afferents_by_names("Ia_Ext", "Ia_IN_Ext", 10)

    std = float(ic_noise_std)
    n = int(system.net.N)
    if std <= 0.0:
        v_noise = np.zeros(n)
    else:
        # Re-seed so final IC depends only on (seed, std), not on package ctor draws.
        if seed is not None:
            np.random.seed(seed)
        v_noise = np.random.normal(0.0, std, n)
    system.net.set_init_conditions(v_noise=v_noise)
    return system
