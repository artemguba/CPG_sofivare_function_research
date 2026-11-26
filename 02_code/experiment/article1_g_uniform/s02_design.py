"""grid_design.csv — all required nodes and n, declared before new jobs."""
from __future__ import annotations

import pandas as pd

from experiment.article1_g_uniform.common import (
    DT_MS, EXTRA100_RULE, N_LOCAL, N_SURVEY, PT_2020, STATIC_MS, g5_nodes, local_nodes,
)
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log, write_json


def main() -> pd.DataFrame:
    run = current_run()
    rows = []
    for a, b in g5_nodes():
        rows.append({
            "grid": "G5", "i_flex": a, "i_ext": b, "n_required": N_SURVEY,
            "dt_ms": DT_MS, "duration_ms": STATIC_MS, "noise_mode": "relative",
            "role": "survey_uniform",
        })
    for a, b in local_nodes():
        rows.append({
            "grid": "L", "i_flex": a, "i_ext": b, "n_required": N_LOCAL,
            "dt_ms": DT_MS, "duration_ms": STATIC_MS, "noise_mode": "relative",
            "role": "local_confirm",
        })
    rows.append({
        "grid": "point", "i_flex": PT_2020[0], "i_ext": PT_2020[1], "n_required": N_LOCAL,
        "dt_ms": DT_MS, "duration_ms": STATIC_MS, "noise_mode": "relative",
        "role": "working_seed_20_20",
    })
    df = pd.DataFrame(rows)
    df.to_csv(run / "04_numerics" / "grid_design.csv", index=False)
    write_json(run / "04_numerics" / "extra100_rule_frozen.json", {
        **EXTRA100_RULE,
        "frozen_before_new_map": True,
        "note": "Applied only after all 1681 G5 n=20 survey cells exist. Does not replace n=20.",
    })
    append_log(run, f"s02: design G5={len(g5_nodes())} L={len(local_nodes())} rows={len(df)}")
    return df


if __name__ == "__main__":
    main()
