"""runs_manifest.csv: one row per realization, relative NPZ path, SHA-256."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from experiment.article1_g_closeout.paths import rel_trace, resolve_trace
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log, sha256_file


def _rel(run: Path, val: str) -> str:
    r = rel_trace(val)
    if r:
        return r
    s = str(val).replace("\\", "/")
    rs = str(run).replace("\\", "/")
    if rs in s:
        return s.split(rs, 1)[1].lstrip("/")
    return s


def main() -> pd.DataFrame:
    run = current_run()
    per = pd.read_csv(run / "05_processed" / "per_run_metrics.csv", low_memory=False)
    rows = []
    missing = 0
    for r in per.itertuples(index=False):
        rel = _rel(run, str(getattr(r, "trace", "") or ""))
        p = resolve_trace(run, rel)
        sha = sha256_file(p) if p is not None else ""
        if p is None:
            missing += 1
        rows.append({
            "i_flex": r.i_flex, "i_ext": r.i_ext, "noise_seed": r.noise_seed,
            "dt_ms": r.dt_ms, "noise_mode": getattr(r, "noise_mode", "relative"),
            "duration_ms": getattr(r, "duration_ms", 10000.0),
            "stage": getattr(r, "stage", ""),
            "source": getattr(r, "source", ""),
            "trace": rel,
            "sha256": sha,
        })
    man = pd.DataFrame(rows)
    man.to_csv(run / "05_processed" / "runs_manifest.csv", index=False)
    append_log(run, f"s05: manifest n={len(man)} missing_npz={missing}")
    print({"n": len(man), "missing_npz": missing}, flush=True)
    return man


if __name__ == "__main__":
    main()
