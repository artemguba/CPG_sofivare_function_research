"""TZ G §1: s=1 identity, s=0 zeros only two synapses, switch does not reset state."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g.common import CPG_N_EXT, CPG_N_FLEX, SEED0, W_EXT_TO_FLEX, W_FLEX_TO_EXT, append_log, write_json
from experiment.article1_g.model import applied_W, simulate_g, static_g
from experiment.article1_g.s00_setup import current_run
from experiment.article1_muscle.model import Segment, static
from experiment.fullsys import build_fullsys
from experiment.article1_muscle.model import extract


def main() -> None:
    run = current_run()
    rows = []
    # s=1 vs original fixed
    for seed in range(SEED0["tests"], SEED0["tests"] + 4):
        a = static(14.0, 14.0, seed, dt_ms=0.025, scheme="fixed", rec_dt_ms=1.0)
        b = static_g(14.0, 14.0, seed, s=1.0, dt_ms=0.025, rec_dt_ms=1.0)
        n = min(a["F_flex"].size, b["F_flex"].size)
        dF = float(np.max(np.abs(a["F_flex"][:n] - b["F_flex"][:n])))
        dFe = float(np.max(np.abs(a["F_ext"][:n] - b["F_ext"][:n])))
        rows.append({"test": "s1_matches_fixed", "seed": seed, "maxabs_dF_flex": dF, "maxabs_dF_ext": dFe, "pass": bool(dF < 1e-8 and dFe < 1e-8)})

    sys = build_fullsys(seed=SEED0["tests"], disabled=None, ic_noise_std=0.5)
    W0 = extract(sys)["params"]["W"]
    W1 = applied_W(W0, 1.0)
    Wz = applied_W(W0, 0.0)
    mask = np.ones(W0.shape, dtype=bool)
    mask[CPG_N_EXT, CPG_N_FLEX] = False
    mask[CPG_N_FLEX, CPG_N_EXT] = False
    rows.append({"test": "s1_W71_is_signed_0.8", "seed": SEED0["tests"], "maxabs_dF_flex": abs(W1[CPG_N_EXT, CPG_N_FLEX] - W_FLEX_TO_EXT), "pass": bool(abs(W1[CPG_N_EXT, CPG_N_FLEX] - (-0.8)) < 1e-12)})
    rows.append({"test": "s1_W17_is_signed_0.6", "seed": SEED0["tests"], "maxabs_dF_flex": abs(W1[CPG_N_FLEX, CPG_N_EXT] - W_EXT_TO_FLEX), "pass": bool(abs(W1[CPG_N_FLEX, CPG_N_EXT] - (-0.6)) < 1e-12)})
    rows.append({"test": "s0_only_two_zero", "seed": SEED0["tests"], "maxabs_dF_flex": float(np.max(np.abs(Wz[mask] - W0[mask]))),
                 "pass": bool(Wz[CPG_N_EXT, CPG_N_FLEX] == 0.0 and Wz[CPG_N_FLEX, CPG_N_EXT] == 0.0 and np.max(np.abs(Wz[mask] - W0[mask])) == 0.0)})
    rows.append({"test": "s1_other_W_unchanged", "seed": SEED0["tests"], "maxabs_dF_flex": float(np.max(np.abs(W1[mask] - W0[mask]))),
                 "pass": bool(np.max(np.abs(W1[mask] - W0[mask])) == 0.0)})
    rows.append({"test": "baseline_W71_W17", "seed": SEED0["tests"], "maxabs_dF_flex": float(W0[CPG_N_EXT, CPG_N_FLEX]),
                 "maxabs_dF_ext": float(W0[CPG_N_FLEX, CPG_N_EXT]),
                 "pass": bool(abs(W0[CPG_N_EXT, CPG_N_FLEX] - (-0.8)) < 1e-12 and abs(W0[CPG_N_FLEX, CPG_N_EXT] - (-0.6)) < 1e-12)})

    # switch: states continuous, weights jump
    dt = 0.025
    t_sw = 200.0
    rec = simulate_g(
        [Segment(0.0, 400.0, 14.0, 14.0, 14.0, 14.0)],
        400.0,
        SEED0["tests"],
        dt_ms=dt,
        rec_dt_ms=dt,
        s_levels=((0.0, 1.0), (t_sw, 0.0)),
    )
    chg = np.flatnonzero(np.diff(rec["s"]) != 0)
    k_old = int(chg[0]) if chg.size else 0
    k = k_old + 1
    rows.append({"test": "switch_s_jumps", "seed": SEED0["tests"], "maxabs_dF_flex": float(abs(rec["s"][k] - rec["s"][k_old])),
                 "pass": bool(chg.size == 1 and rec["s"][k_old] == 1.0 and rec["s"][k] == 0.0)})
    rows.append({"test": "switch_W_jumps", "seed": SEED0["tests"], "maxabs_dF_flex": float(rec["W71"][k]), "maxabs_dF_ext": float(rec["W71"][k_old]),
                 "pass": bool(abs(rec["W71"][k] - 0.0) < 1e-12 and abs(rec["W71"][k_old] - (-0.8)) < 1e-12)})
    dF = float(abs(rec["F_flex"][k] - rec["F_flex"][k_old]))
    dq = float(abs(rec["q"][k] - rec["q"][k_old]))
    dV = float(np.max(np.abs(rec["V"][k] - rec["V"][k_old])))
    rows.append({"test": "switch_state_not_reset", "seed": SEED0["tests"], "maxabs_dF_flex": dF, "maxabs_dF_ext": dq,
                 "pass": bool(dF < 1.0 and dq < 0.5 and dV < 40.0)})

    df = pd.DataFrame(rows)
    df.to_csv(run / "03_tests" / "weight_implementation_tests.csv", index=False)
    payload = {"n": int(len(df)), "n_pass": int(df["pass"].sum()), "failed": df.loc[~df["pass"], "test"].tolist()}
    write_json(run / "03_tests" / "weight_implementation_tests.json", payload)
    from experiment.article1_g.common import log_deviation
    log_deviation(
        run,
        "Связи полуцентров тормозные: в матрице модели W[7,1]=−0,8 и W[1,7]=−0,6 "
        "(модули 0,8 и 0,6 как в ТЗ; знак задаёт маска M<0). Иначе s=1 не совпадает с fixed.",
    )
    append_log(run, f"s01: weight tests {payload['n_pass']}/{payload['n']} pass; failed={payload['failed']}")
    if payload["n_pass"] != payload["n"]:
        raise RuntimeError(f"weight implementation tests failed: {payload['failed']}")


if __name__ == "__main__":
    main()
