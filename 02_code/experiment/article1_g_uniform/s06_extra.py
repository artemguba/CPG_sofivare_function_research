"""Extra n=100: frozen rule on the completed G5 n=20 survey. Not a substitute for n=20."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_uniform.common import (
    DT_MS, EXTRA100_RULE, L_HI, L_LO, N_LOCAL, SEED_L_NEW, STATIC_MS, g5_nodes, on_g5,
)
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log, write_json

SEED_EXTRA = 430000


def _in_L(a, b) -> bool:
    return L_LO - 1e-9 <= a <= L_HI + 1e-9 and L_LO - 1e-9 <= b <= L_HI + 1e-9


def _neighbors(a, b) -> list[tuple[float, float]]:
    out = []
    for da, db in ((5, 0), (-5, 0), (0, 5), (0, -5)):
        x, y = a + da, b + db
        if on_g5(x, y):
            out.append((x, y))
    return out


def select_cells(cells: pd.DataFrame) -> list[tuple[float, float]]:
    hi_min = float(EXTRA100_RULE["wilson_hi_min"])
    cls = EXTRA100_RULE["class"]
    col = f"hi_{cls}"
    seeds = []
    for _, r in cells.iterrows():
        a, b = float(r.i_flex), float(r.i_ext)
        if _in_L(a, b):
            continue
        if float(r.get(col, np.nan) or np.nan) >= hi_min:
            seeds.append((a, b))
    seen = set(seeds)
    out = list(seeds)
    for a, b in seeds:
        for nb in _neighbors(a, b):
            if nb not in seen and not _in_L(*nb):
                seen.add(nb)
                out.append(nb)
    return sorted(out)


def main() -> dict:
    run = current_run()
    cells = pd.read_csv(run / "05_processed" / "grid5_cells.csv")
    if len(cells) < 1681:
        raise RuntimeError(f"extra100 forbidden until G5 complete; have {len(cells)}")
    if int((cells.n_runs < 20).sum()) > 0:
        raise RuntimeError("extra100 forbidden: some G5 nodes have n<20")
    pts = select_cells(cells)
    per = pd.read_csv(run / "05_processed" / "per_run_metrics.csv", low_memory=False)
    jobs = []
    for a, b in pts:
        have = per[np.isclose(per.i_flex, a) & np.isclose(per.i_ext, b)]
        if "dt_ms" in have.columns:
            have = have[np.isclose(pd.to_numeric(have.dt_ms, errors="coerce"), DT_MS)]
        n_have = int(have.noise_seed.nunique()) if len(have) else 0
        used = set(int(s) for s in have.noise_seed.tolist()) if n_have else set()
        k = 0
        while n_have < N_LOCAL:
            s = SEED_EXTRA + k
            k += 1
            if s in used:
                continue
            used.add(s)
            n_have += 1
            jobs.append(("extra100", a, b, int(s), DT_MS, STATIC_MS, str(run), 1, "relative", -1.0, -1.0))
    pd.DataFrame(jobs, columns=["stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "duration_ms",
                                "run_s", "save_tr", "noise_mode", "sf", "se"]).to_csv(
        run / "raw" / "extra100_jobs.csv", index=False)
    write_json(run / "06_statistics" / "extra100_selection.json", {
        "rule": EXTRA100_RULE, "n_cells": len(pts), "cells": pts, "n_new_jobs": len(jobs),
        "applied_after_g5_complete": True,
    })
    append_log(run, f"s06: extra100 cells={len(pts)} jobs={len(jobs)}")
    return {"n_cells": len(pts), "n_jobs": len(jobs)}


if __name__ == "__main__":
    main()
