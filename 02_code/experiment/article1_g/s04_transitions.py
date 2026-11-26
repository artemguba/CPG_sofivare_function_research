"""TZ G §3: paired s switches in a continuous run."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g.common import N_JOBS_DEFAULT, REC_TRACE_MS, SEED0, append_log, incremental_jobs, md_table, read_json, wilson_ci, write_json
from experiment.article1_g.model import simulate_g
from experiment.article1_g.s00_setup import current_run
from experiment.article1_muscle.events import detect_events
from experiment.article1_muscle.metrics import segment_windows, static_score
from experiment.article1_muscle.model import Segment

T_SW = 20_000.0
T_END = 60_000.0
EVENT_KEYS = (
    "t_first_ms", "t_stable_ms", "t_loss_ms", "t_relapse_ms", "end_working", "frac_working",
    "established", "relapse", "lost", "n_dropouts_after_stable",
)


def job(label: str, i_f: float, i_e: float, s0: float, s1: float, seed: int, dt: float) -> dict:
    rec = simulate_g(
        [Segment(0.0, T_END, i_f, i_f, i_e, i_e)],
        T_END,
        seed,
        dt_ms=dt,
        rec_dt_ms=REC_TRACE_MS,
        s_levels=((0.0, s0), (T_SW, s1)),
    )
    pre = static_score(rec, score_ms=5_000.0, t_end_ms=T_SW)
    wins = pd.DataFrame(segment_windows(rec, T_SW, T_END))
    ev = detect_events(wins, T_SW) if len(wins) else {}
    return {
        "label": label,
        "i_flex": i_f,
        "i_ext": i_e,
        "s0": s0,
        "s1": s1,
        "noise_seed": seed,
        "dt_ms": dt,
        "pre_working": int(pre.get("muscle_working", 0)),
        "pre_plv": pre.get("plv"),
        **{k: ev.get(k) for k in EVENT_KEYS},
    }


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    spec = read_json(run / "06_statistics" / "weight_switch_s.json")
    points = {
        "hist_14_14": (14.0, 14.0),
        "interior_17_15": (17.0, 15.0),
    }
    jobs = []
    pairs = []
    for item in spec.get("pairs", []):
        lab = item["label"]
        if lab not in points:
            continue
        i_f, i_e = points[lab]
        s0, s1 = float(item["s_low"]), float(item["s_high"])
        if abs(s0 - s1) < 1e-9:
            continue
        pairs.append({"label": lab, "s_low": s0, "s_high": s1})
        for a, b, name in ((s0, s1, "low_to_high"), (s1, s0, "high_to_low")):
            for k in range(40):
                jobs.append((f"{lab}:{name}", i_f, i_e, a, b, SEED0["trans"] + k, 0.025))
    write_json(run / "06_statistics" / "weight_transition_pairs.json", {"pairs": pairs})
    df = incremental_jobs(jobs, job, run / "raw" / "weight_transition_runs.csv", n_jobs, ("label", "s0", "s1", "noise_seed"), key_pos=(0, 3, 4, 5))
    rows = []
    for lab, g in df.groupby("label"):
        n = len(g)
        k_st = int(np.isfinite(g["t_stable_ms"]).sum()) if "t_stable_ms" in g.columns else 0
        k_end = int(pd.to_numeric(g.get("end_working"), errors="coerce").fillna(0).sum()) if "end_working" in g.columns else 0
        lo_s, hi_s = wilson_ci(k_st, n)
        lo_e, hi_e = wilson_ci(k_end, n)
        rows.append({
            "pair": lab, "n": n, "s0": float(g["s0"].iloc[0]), "s1": float(g["s1"].iloc[0]),
            "k_stable": k_st, "p_stable": k_st / n, "p_st_ci_low": lo_s, "p_st_ci_high": hi_s,
            "k_end_working": k_end, "p_end": k_end / n, "p_end_ci_low": lo_e, "p_end_ci_high": hi_e,
            "median_t_stable_ms": float(np.nanmedian(g["t_stable_ms"])) if "t_stable_ms" in g.columns else np.nan,
        })
    sm = pd.DataFrame(rows)
    sm.to_csv(run / "06_statistics" / "weight_transitions.csv", index=False)
    (run / "06_statistics" / "weight_transitions.md").write_text("# Переключения s\n\n" + md_table(sm, ".3g") + "\n", encoding="utf-8")
    append_log(run, f"s04: transitions {len(df)} runs; pairs={pairs}")


if __name__ == "__main__":
    import sys
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
