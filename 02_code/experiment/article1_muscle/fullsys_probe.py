"""Tiny probe of muscle units on a freshly built system. Isolated to keep worker imports light."""
from __future__ import annotations

from experiment.article1_muscle.integrator import diagnose_units
from experiment.fullsys import build_fullsys


def probe_units() -> dict:
    system = build_fullsys(seed=0, ic_noise_std=0.0)
    return diagnose_units(system)
