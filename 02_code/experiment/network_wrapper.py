"""Network construction and lesion application."""
from __future__ import annotations

import copy
import numpy as np

from SpikingNN.core.Izh_net import Izhikevich_IO_Network, types2params

from experiment.network_config import BASELINE_WEIGHTS, NEURON_NAMES, NEURON_TYPES
from experiment.rybak2002_data import (
    rybak2002_afferents,
    rybak2002_mask,
    rybak2002_p,
    rybak2002_tau,
    rybak2002_weights,
)


def _parse_connection(name: str) -> tuple[str, str]:
    if "->" in name:
        src, tgt = name.split("->", 1)
    else:
        src, tgt = name.split("-", 1)
    return src.strip(), tgt.strip()


def build_q_app(input_size: int = 4) -> np.ndarray:
    """Route external drive to CPG_IN/CPG_N flex and ext (PDF / TZ mapping)."""
    if input_size == 2:
        q = np.zeros((12, 2))
        q[0, 0] = 1.0
        q[6, 1] = 1.0
        return q
    if input_size == 4:
        q = np.zeros((12, 4))
        q[0, 0] = 1.0   # ch0 -> CPG_IN_Flex
        q[1, 1] = 1.0   # ch1 -> CPG_N_Flex
        q[6, 2] = 1.0   # ch2 -> CPG_IN_Ext
        q[7, 3] = 1.0   # ch3 -> CPG_N_Ext
        return q
    raise ValueError(f"Unsupported input_size={input_size}")


# Baseline magnitudes for reciprocal half-center inhibition (CPG_N ↔ CPG_N)
CPG_N_RECIPROCAL_BASE = {
    "CPG_N_Flex->CPG_N_Ext": 0.8,
    "CPG_N_Ext->CPG_N_Flex": 0.6,
}


def reciprocal_cpg_n_overrides(scale: float) -> dict[str, float]:
    """Scale both CPG_N half-center synapses, keeping the 0.8:0.6 ratio."""
    s = float(scale)
    return {conn: base * s for conn, base in CPG_N_RECIPROCAL_BASE.items()}


def apply_weight_overrides(net, overrides: dict[str, float] | None) -> None:
    if not overrides:
        return
    for conn, w in overrides.items():
        src, tgt = _parse_connection(conn)
        net.set_weights_by_names(src, tgt, float(w))


def build_network(
    seed: int | None = None,
    disabled: list[str] | None = None,
    input_size: int = 4,
    weight_overrides: dict[str, float] | None = None,
    ic_noise_std: float = 0.5,
):
    if seed is not None:
        np.random.seed(seed)

    a, b, c, d = types2params(NEURON_TYPES)
    a = np.array(a, copy=True)
    a[1] = 0.005
    a[7] = 0.005

    net = Izhikevich_IO_Network(
        N=12,
        M=rybak2002_mask().copy(),
        W=rybak2002_weights().copy(),
        tau_syn=rybak2002_tau().copy(),
        a=a, b=b, c=c, d=d,
        names=list(NEURON_NAMES),
        input_size=input_size,
        output_size=2,
        afferent_size=6,
        Q_app=build_q_app(input_size),
        Q_aff=rybak2002_afferents(),
        P=rybak2002_p(),
    )

    for conn, w in BASELINE_WEIGHTS.items():
        src, tgt = _parse_connection(conn)
        net.set_weights_by_names(src, tgt, w)

    apply_weight_overrides(net, weight_overrides)

    if disabled:
        disable_connections(net, disabled)

    std = float(ic_noise_std)
    if std <= 0.0:
        v_noise = np.zeros(12)
    else:
        v_noise = np.random.normal(0, std, 12)
    net.set_init_conditions(v_noise=v_noise)
    return net


def disable_connections(net, connections: list[str]) -> None:
    for conn in connections:
        src, tgt = _parse_connection(conn)
        try:
            si = NEURON_NAMES.index(src)
            ti = NEURON_NAMES.index(tgt)
        except ValueError:
            continue
        net.M[ti, si] = 0.0
        net.W[ti, si] = 0.0
        net.tau_syn[ti, si] = 0.0
