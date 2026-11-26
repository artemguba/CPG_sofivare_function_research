"""Legacy kernel must reproduce SpikingNN step-by-step (all V, F_flex, F_ext, afferent-driven q)."""
from __future__ import annotations

import time

import numpy as np

from experiment.article1_final.sim import _iapp
from experiment.article1_muscle.model import static
from experiment.fullsys import build_fullsys


def spikingnn_reference(i_f: float, i_e: float, seed: int, dt: float, dur_ms: float, noise: float) -> dict:
    np.random.seed(int(seed))
    system = build_fullsys(seed=int(seed), disabled=None, ic_noise_std=0.5)
    n = int(round(dur_ms / dt))
    out = {"V": np.zeros((n, system.net.N)), "F_flex": np.zeros(n), "F_ext": np.zeros(n), "q": np.zeros(n)}
    for k in range(n):
        system.step(dt, Iapp=_iapp(i_f, i_e, noise))
        out["V"][k] = system.net.V
        out["F_flex"][k] = system.F_flex
        out["F_ext"][k] = system.F_ext
        out["q"][k] = system.q
    return out


def check(i_f: float, i_e: float, seed: int, dt: float, dur_ms: float, noise: float) -> dict:
    t0 = time.perf_counter()
    ref = spikingnn_reference(i_f, i_e, seed, dt, dur_ms, noise)
    t_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    new = static(i_f, i_e, seed, duration_ms=dur_ms, dt_ms=dt, scheme="legacy", noise_percent=noise, rec_dt_ms=dt)
    t_new = time.perf_counter() - t0
    out = {"i_flex": i_f, "i_ext": i_e, "seed": seed, "dt_ms": dt, "noise_percent": noise, "duration_ms": dur_ms, "n_steps": ref["F_flex"].size}
    for k in ("V", "F_flex", "F_ext", "q"):
        out[f"maxabs_{k}"] = float(np.max(np.abs(ref[k] - new[k])))
    out["max_F_flex_ref"] = float(np.max(ref["F_flex"]))
    out["t_spikingnn_s"] = round(t_ref, 3)
    out["t_kernel_s"] = round(t_new, 4)
    out["pass"] = bool(max(out["maxabs_F_flex"], out["maxabs_F_ext"], out["maxabs_q"]) < 1e-8)
    return out


def run_all(dur_ms: float = 3000.0) -> list[dict]:
    rows = []
    for i_f, i_e in ((14.0, 14.0), (6.5, 6.5), (2.0, 2.0), (10.0, 16.0)):
        for dt in (0.2, 0.1, 0.05):
            for noise, seed in ((0.05, 50000), (0.0, 50000), (0.05, 50001)):
                rows.append(check(i_f, i_e, seed, dt, dur_ms, noise))
    return rows


if __name__ == "__main__":
    for r in run_all():
        print({k: r[k] for k in ("i_flex", "i_ext", "dt_ms", "noise_percent", "seed", "maxabs_V", "maxabs_F_flex", "maxabs_q", "max_F_flex_ref", "pass")})
