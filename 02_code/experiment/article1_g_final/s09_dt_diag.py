"""Fine dt on diagonal 38-42 including 39,41; (40,40) 0.003125 vs 0.0015625."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_g_final.common import (
    DT_MS_FINER, N_DT, SEED_DT0, STATIC_MS, TOL, append_log, incremental_jobs,
    log_deviation, n_jobs_for_dt, write_json,
)
from experiment.article1_g_final.jobs import job_static
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.stats import dt_compare

KEYS = ("stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "noise_mode")
DIAG = (38.0, 39.0, 40.0, 41.0, 42.0)
DT_ULTRA = 0.0015625
DT_EXISTING = (0.025, 0.0125, 0.00625, 0.003125)


def _pt(df, a, b, dt):
    if df.empty:
        return df
    return df[np.isclose(df.i_flex, a) & np.isclose(df.i_ext, b) & np.isclose(df.dt_ms, dt)]


def _concat(parts):
    parts = [p for p in parts if p is not None and len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main(n_jobs: int | None = None) -> None:
    run = current_run()
    parts = []
    for name in ("dt_runs.csv", "dt_0.003125.csv"):
        p = run / "raw" / name
        if p.exists():
            parts.append(pd.read_csv(p, low_memory=False))
    df = _concat(parts)
    if len(df):
        keys = [c for c in KEYS if c in df.columns]
        df = df.drop_duplicates(subset=keys, keep="last")
    if len(df) and "atlas_type" in df.columns:
        df = reclassify_frame(df)

    # 39 and 41 were not in DT_POINTS; run 0.0125 / 0.00625 / 0.003125
    need = []
    for a in (39.0, 41.0):
        for dt in (0.0125, 0.00625, DT_MS_FINER):
            have = _pt(df, a, a, dt) if len(df) else pd.DataFrame()
            if len(have) < N_DT:
                need.append((a, dt, N_DT - len(have)))
    jobs = []
    for a, dt, nmiss in need:
        start = len(_pt(df, a, a, dt)) if len(df) else 0
        for k in range(start, start + nmiss):
            jobs.append(("dt", a, a, SEED_DT0 + k, dt, STATIC_MS, str(run), 1, "relative", -1.0, -1.0))
    if jobs:
        # split by dt for n_jobs cap
        by_dt = {}
        for j in jobs:
            by_dt.setdefault(j[4], []).append(j)
        extra_parts = []
        for dt, js in by_dt.items():
            nj = n_jobs_for_dt(dt, n_jobs)
            append_log(run, f"s09: new diag dt={dt} jobs={len(js)} n_jobs={nj}")
            extra_parts.append(incremental_jobs(js, job_static, run / "raw" / f"dt_diag_{dt}.csv",
                                                 nj, KEYS, key_pos=(0, 1, 2, 3, 4, 8),
                                                 chunk=24 if dt > 0.007 else 12))
        extra = _concat(extra_parts)
        df = _concat([df, extra])

    if len(df):
        df = reclassify_frame(df)
        df.to_csv(run / "raw" / "dt_runs_all.csv", index=False)

    cmp_rows, per = [], {}
    pairs = [(0.025, 0.0125), (0.0125, 0.00625), (0.00625, 0.003125)]
    points = sorted({(float(a), float(b)) for a, b in zip(df.i_flex, df.i_ext)}) if len(df) else []
    focus = [(x, x) for x in DIAG] + [(36.0, 36.0), (20.0, 20.0), (0.0, 0.0),
                                      (50.0, 190.0), (190.0, 50.0), (120.0, 120.0)]
    for a, b in focus:
        for coarse, fine in pairs:
            aa, bb = _pt(df, a, b, coarse), _pt(df, a, b, fine)
            if len(aa) < 8 or len(bb) < 8:
                continue
            res = dt_compare(aa, bb)
            lab = f"({a:g},{b:g})"
            per.setdefault(lab, {})[f"{coarse}_vs_{fine}"] = res["overall"]
            cmp_rows.append({"i_flex": a, "i_ext": b, "dt_coarse": coarse, "dt_fine": fine,
                             "overall": res["overall"], "n_coarse": len(aa), "n_fine": len(bb)})
            pd.DataFrame(res["rows"]).assign(i_flex=a, i_ext=b, dt_coarse=coarse, dt_fine=fine).to_csv(
                run / "04_numerics" / f"dt_detail_{a:g}_{b:g}_{coarse}_{fine}.csv", index=False)

    # (40,40) ultrafine if 0.00625 vs 0.003125 failed
    st40 = per.get("(40,40)", {}).get("0.00625_vs_0.003125", "fail")
    have_u = _pt(df, 40.0, 40.0, DT_ULTRA) if len(df) else pd.DataFrame()
    if st40 != "pass":
        n_have = len(have_u)
        jobs_u = [("dt", 40.0, 40.0, SEED_DT0 + k, DT_ULTRA, STATIC_MS, str(run), 1, "relative", -1.0, -1.0)
                  for k in range(n_have, N_DT)]
        if jobs_u:
            nj = n_jobs_for_dt(DT_ULTRA, n_jobs)
            append_log(run, f"s09: (40,40) dt={DT_ULTRA} jobs={len(jobs_u)} n_jobs={nj}")
            extra_u = incremental_jobs(jobs_u, job_static, run / "raw" / f"dt_{DT_ULTRA}.csv",
                                       nj, KEYS, key_pos=(0, 1, 2, 3, 4, 8), chunk=6)
            df = _concat([df, extra_u])
            df = reclassify_frame(df)
            df.to_csv(run / "raw" / "dt_runs_all.csv", index=False)
        aa, bb = _pt(df, 40.0, 40.0, DT_MS_FINER), _pt(df, 40.0, 40.0, DT_ULTRA)
        if len(aa) >= 8 and len(bb) >= 8:
            res = dt_compare(aa, bb)
            per.setdefault("(40,40)", {})[f"{DT_MS_FINER}_vs_{DT_ULTRA}"] = res["overall"]
            cmp_rows.append({"i_flex": 40.0, "i_ext": 40.0, "dt_coarse": DT_MS_FINER, "dt_fine": DT_ULTRA,
                             "overall": res["overall"], "n_coarse": len(aa), "n_fine": len(bb)})
            pd.DataFrame(res["rows"]).assign(i_flex=40.0, i_ext=40.0, dt_coarse=DT_MS_FINER, dt_fine=DT_ULTRA).to_csv(
                run / "04_numerics" / f"dt_detail_40_40_{DT_MS_FINER}_{DT_ULTRA}.csv", index=False)
        else:
            log_deviation(run, f"(40,40) ultrafine incomplete n_fine={len(bb)}; stop at compute limit")
            per.setdefault("(40,40)", {})[f"{DT_MS_FINER}_vs_{DT_ULTRA}"] = "undefined"
            cmp_rows.append({"i_flex": 40.0, "i_ext": 40.0, "dt_coarse": DT_MS_FINER, "dt_fine": DT_ULTRA,
                             "overall": "undefined", "n_coarse": len(aa), "n_fine": len(bb)})

    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(run / "04_numerics" / "dt_convergence.csv", index=False)

    def ok0125(pt):
        st = per.get(pt, {}).get("0.0125_vs_0.00625")
        return st in ("pass", "pass_rest")

    def confirmed_step(pt: str) -> dict:
        seq = [("0.025_vs_0.0125", 0.025), ("0.0125_vs_0.00625", 0.0125),
               ("0.00625_vs_0.003125", 0.00625), ("0.003125_vs_0.0015625", 0.003125)]
        info = per.get(pt, {})
        finest_pass = None
        for key, coarse in seq:
            st = info.get(key)
            if st in ("pass", "pass_rest"):
                finest_pass = coarse
        # production claim uses coarsest passing production pair 0.0125 vs 0.00625
        prod = info.get("0.0125_vs_0.00625")
        rest = info.get("0.0125_vs_0.00625") == "pass_rest" or info.get("0.00625_vs_0.003125") == "pass_rest"
        sensitive = prod not in ("pass", "pass_rest")
        return {"production_0125_vs_00625": prod, "finest_coarse_that_passed": finest_pass,
                "rest_class_ok": rest, "sensitive_or_unconfirmed": bool(sensitive),
                "pairs": info}

    status = {p: confirmed_step(p) for p in per}
    # (0,0): rest class is the claim
    rest00 = status.get("(0,0)", {})
    excluded = [p for p, st in status.items() if st.get("sensitive_or_unconfirmed") and p != "(0,0)"]
    if rest00.get("rest_class_ok") or rest00.get("production_0125_vs_00625") == "pass_rest":
        rest_note = "freq/C/phase undefined at rest is not instability; inactive class checked across dts"
    else:
        rest_note = "rest-class comparison recorded in dt_detail; do not treat NaN metrics as fail of rest"
    write_json(run / "06_statistics" / "dt_choice.json", {
        "dt_main_ms": 0.0125,
        "reason": "production 0.0125 with exclusions; no exact boundary",
        "per_point": per,
        "status": status,
        "excluded_from_boundary": excluded,
        "rest_00": rest_note,
        "n_per_cell": N_DT,
        "tol": TOL,
        "rule": "entire 95% CI of difference inside frozen TOL; rest metrics not_defined skipped",
        "compute_limit_dt_ms": DT_ULTRA,
    })
    append_log(run, f"s09: excluded={excluded} rest00={rest_note[:40]}")


if __name__ == "__main__":
    main()
