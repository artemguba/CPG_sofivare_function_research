"""Rebuild flex-peak cycle tables from NPZ traces. Cycle JSON files are not used."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from experiment.article1_g_closeout.common import T_END_MS, T_SWITCH_MS
from experiment.article1_g_closeout.paths import load_npz
from experiment.article1_g_closeout.scoring import cycles_from_npz


def recover(run: Path, switch_csv: Path | None = None) -> pd.DataFrame:
    src = pd.read_csv(switch_csv or (run / "05_processed" / "switch_runs.csv"), low_memory=False)
    rows = []
    for rec in src.to_dict("records"):
        z = load_npz(run, rec.get("trace", ""))
        if z is None:
            continue
        t_sw = float(rec.get("t_switch_ms", T_SWITCH_MS) or T_SWITCH_MS)
        for c in cycles_from_npz(z["t_ms"], z["F_flex"], z["F_ext"], t_sw, T_END_MS):
            rows.append({"pair": rec.get("pair"), "noise_seed": rec.get("noise_seed"),
                         "trace": rec.get("trace"), "control_type": "sham_end" if int(rec.get("sham") or 0) else "switch",
                         **c})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    args = p.parse_args()
    run = Path(args.run_dir).resolve()
    df = recover(run)
    out = run / "05_processed" / "switch_cycles_recovered.csv"
    df.to_csv(out, index=False)
    print(out, "n=", len(df))


if __name__ == "__main__":
    main()
