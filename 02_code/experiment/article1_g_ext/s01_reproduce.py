"""TZ §1: repeat Oct 5 points with the same seeds; stop the new series on mismatch."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_ext.common import DT_MS, MUSCLE_RUN, REPRO_POINTS, REPRO_STOP, SEED0, append_log, md_table, write_json
from experiment.article1_g_ext.s00_setup import current_run
from experiment.article1_g_ext.scoring import score_ext
from experiment.article1_muscle.model import static

N_REPRO = 12
COMPARE = ("muscle_working", "freq_hz", "plv", "phase_error_deg", "amp_flex", "amp_ext", "coactivation", "cv")


def main() -> None:
    run = current_run()
    old = pd.read_csv(MUSCLE_RUN / "raw" / "map_runs.csv")
    old = old[old["grid"] == "main"] if "grid" in old.columns else old
    rows = []
    for i_f, i_e in REPRO_POINTS:
        for k in range(N_REPRO):
            seed = SEED0["archive"] + k
            rec = static(i_f, i_e, seed, dt_ms=DT_MS, scheme="fixed")
            sc = score_ext(rec)
            hit = old[(np.isclose(old["i_flex"], i_f)) & (np.isclose(old["i_ext"], i_e)) & (old["noise_seed"] == seed)]
            row = {"i_flex": i_f, "i_ext": i_e, "noise_seed": seed, "n_old": int(len(hit))}
            if hit.empty:
                row["pass"] = False
                row["reason"] = "missing_old_row"
            else:
                o = hit.iloc[0]
                ok = True
                reasons = []
                if int(sc["muscle_working"]) != int(o["muscle_working"]):
                    ok = False
                    reasons.append("muscle_working")
                for col, lim in REPRO_STOP.items():
                    a, b = sc.get(col, np.nan), o[col]
                    row[f"d_{col}"] = float(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan
                    if np.isfinite(a) and np.isfinite(b) and abs(a - b) > lim:
                        ok = False
                        reasons.append(col)
                    elif np.isfinite(a) != np.isfinite(b):
                        ok = False
                        reasons.append(col + "_nan")
                row["pass"] = bool(ok)
                row["reason"] = ",".join(reasons)
            for col in COMPARE:
                row[f"new_{col}"] = sc.get(col)
                if len(hit):
                    row[f"old_{col}"] = hit.iloc[0][col]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(run / "03_tests" / "reproduction_vs_oct5.csv", index=False)
    n_pass = int(df["pass"].sum())
    payload = {"n": int(len(df)), "n_pass": n_pass, "failed": df.loc[~df["pass"], ["i_flex", "i_ext", "noise_seed", "reason"]].to_dict(orient="records")}
    write_json(run / "03_tests" / "reproduction_vs_oct5.json", payload)
    (run / "03_tests" / "reproduction_vs_oct5.md").write_text("# Воспроизведение точек 5 октября\n\n" + md_table(df[["i_flex", "i_ext", "noise_seed", "pass", "reason"]], ".4g") + "\n", encoding="utf-8")
    append_log(run, f"s01: reproduction {n_pass}/{len(df)}; failed={payload['failed']}")
    if n_pass != len(df):
        raise RuntimeError(f"reproduction failed; new series stopped: {payload['failed'][:8]}")


if __name__ == "__main__":
    main()
