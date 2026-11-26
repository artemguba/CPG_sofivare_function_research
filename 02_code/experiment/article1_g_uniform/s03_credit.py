"""Credit 16.10 runs only when protocol matches and the NPZ exists. Do not cherry-pick."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout.paths import rel_trace, resolve_trace
from experiment.article1_g_final.common import rel_sigma
from experiment.article1_g_uniform.common import (
    DT_MS, N_LOCAL, N_SURVEY, PT_2020, SEED_2020_NEW, SEED_G5_NEW, SEED_L_NEW, SRC_RUN,
    SRC_ZIPS, STATIC_MS, g5_nodes, local_nodes,
)
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log, sha256_file, write_json


def _link_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def _protocol_ok(row: dict, npz_path: Path | None) -> tuple[bool, str]:
    if abs(float(row.get("dt_ms", np.nan)) - DT_MS) > 1e-9:
        return False, "dt"
    if str(row.get("noise_mode")) != "relative":
        return False, "noise_mode"
    if npz_path is None or not npz_path.exists():
        return False, "missing_npz"
    sf, se = rel_sigma(float(row["i_flex"]), float(row["i_ext"]))
    got_f = float(row.get("noise_sigma_flex", sf))
    got_e = float(row.get("noise_sigma_ext", se))
    if abs(got_f - sf) > 1e-6 or abs(got_e - se) > 1e-6:
        return False, "sigma"
    return True, "ok"


def _pick_n(g: pd.DataFrame, n: int) -> pd.DataFrame:
    g = g.sort_values(["noise_seed", "stage", "trace"]).drop_duplicates(
        subset=["noise_seed"], keep="first")
    return g.head(n).copy()


def main() -> dict:
    run = current_run()
    src_mp = SRC_RUN / "05_processed" / "map_runs.csv"
    mp = pd.read_csv(src_mp, low_memory=False)
    # link map traces once
    nlink = 0
    src_traces = SRC_RUN / "traces"
    if not any(src_traces.rglob("*.npz")):
        import zipfile
        from experiment.article1_g_uniform.common import PKG
        print("s03: extracting 16.10 map traces (NPZ unchanged)", flush=True)
        for z in SRC_ZIPS:
            if "traces_map" in z.name:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(PKG)
    for sub in ("survey", "diag", "adapt", "branch"):
        sdir = SRC_RUN / "traces" / sub
        if sdir.exists():
            for f in sdir.rglob("*.npz"):
                _link_file(f, run / "traces" / sub / f.relative_to(sdir))
                nlink += 1
    append_log(run, f"s03: linked map traces {nlink}")

    recs = []
    for rec in mp.to_dict("records"):
        rel = rel_trace(rec.get("trace") or "")
        p = resolve_trace(run, rel) or resolve_trace(SRC_RUN, rel)
        ok, why = _protocol_ok(rec, p)
        recs.append({
            "i_flex": rec.get("i_flex"), "i_ext": rec.get("i_ext"),
            "noise_seed": rec.get("noise_seed"), "dt_ms": rec.get("dt_ms"),
            "noise_mode": rec.get("noise_mode"), "stage": rec.get("stage"),
            "trace": rel, "protocol_ok": int(ok), "protocol_reason": why,
            "source": "old", "duration_ms": STATIC_MS,
            "atlas_type_src": rec.get("atlas_type"),
        })
    old = pd.DataFrame(recs)
    ok = old[old.protocol_ok == 1].copy()
    ok.to_csv(run / "05_processed" / "credited_old_all.csv", index=False)
    rejected = old[old.protocol_ok == 0]
    rejected.to_csv(run / "05_processed" / "old_rejected.csv", index=False)

    survey_rows, g5_jobs = [], []
    for a, b in g5_nodes():
        h = ok[np.isclose(ok.i_flex, a) & np.isclose(ok.i_ext, b)]
        pick = _pick_n(h, N_SURVEY)
        n_old = len(pick)
        used_seeds = set(int(s) for s in pick.noise_seed.tolist())
        k = 0
        new_seeds = []
        while len(used_seeds) + len(new_seeds) < N_SURVEY:
            s = SEED_G5_NEW + k
            k += 1
            if s in used_seeds:
                continue
            new_seeds.append(s)
        for _, r in pick.iterrows():
            survey_rows.append({**r.to_dict(), "role": "g5_survey", "sample": "survey20"})
        for s in new_seeds:
            g5_jobs.append(("g5", a, b, int(s), DT_MS, STATIC_MS, str(run), 1, "relative", -1.0, -1.0))
            survey_rows.append({
                "i_flex": a, "i_ext": b, "noise_seed": s, "dt_ms": DT_MS, "noise_mode": "relative",
                "stage": "g5", "trace": "", "protocol_ok": 1, "protocol_reason": "new",
                "source": "new", "duration_ms": STATIC_MS, "role": "g5_survey", "sample": "survey20",
            })
    surv = pd.DataFrame(survey_rows)
    surv.to_csv(run / "05_processed" / "g5_survey_plan.csv", index=False)

    local_rows, loc_jobs = [], []
    for a, b in local_nodes():
        h = ok[np.isclose(ok.i_flex, a) & np.isclose(ok.i_ext, b)]
        pick = _pick_n(h, N_LOCAL)
        used = set(int(s) for s in pick.noise_seed.tolist())
        k = 0
        new_seeds = []
        while len(used) + len(new_seeds) < N_LOCAL:
            s = SEED_L_NEW + k
            k += 1
            if s in used:
                continue
            new_seeds.append(s)
        for _, r in pick.iterrows():
            local_rows.append({**r.to_dict(), "role": "L100", "sample": "local100"})
        for s in new_seeds:
            loc_jobs.append(("local", a, b, int(s), DT_MS, STATIC_MS, str(run), 1, "relative", -1.0, -1.0))
            local_rows.append({
                "i_flex": a, "i_ext": b, "noise_seed": s, "dt_ms": DT_MS, "noise_mode": "relative",
                "stage": "local", "trace": "", "protocol_ok": 1, "protocol_reason": "new",
                "source": "new", "duration_ms": STATIC_MS, "role": "L100", "sample": "local100",
            })
    loc = pd.DataFrame(local_rows)
    loc.to_csv(run / "05_processed" / "local_plan.csv", index=False)

    h20 = ok[np.isclose(ok.i_flex, PT_2020[0]) & np.isclose(ok.i_ext, PT_2020[1])]
    pick20 = _pick_n(h20, N_LOCAL)
    used20 = set(int(s) for s in pick20.noise_seed.tolist())
    jobs20 = []
    k = 0
    while len(used20) < N_LOCAL:
        s = SEED_2020_NEW + k
        k += 1
        if s in used20:
            continue
        used20.add(s)
        jobs20.append(("local", PT_2020[0], PT_2020[1], int(s), DT_MS, STATIC_MS, str(run), 1, "relative", -1.0, -1.0))
    summary = {
        "old_map_runs": int(len(mp)),
        "old_protocol_ok": int(len(ok)),
        "old_rejected": int(len(rejected)),
        "g5_nodes": len(g5_nodes()),
        "g5_nodes_with_20_old": int(
            (surv[surv.source == "old"].groupby(["i_flex", "i_ext"]).size() >= N_SURVEY).sum()
            if len(surv) else 0),
        "g5_new_jobs": len(g5_jobs),
        "L_new_jobs": len(loc_jobs),
        "pt_20_20_new_jobs": len(jobs20),
        "pt_20_20_old": int(len(pick20)),
        "nlink_traces": nlink,
    }
    write_json(run / "06_statistics" / "credit_summary.json", summary)
    # persist job lists
    pd.DataFrame(g5_jobs, columns=["stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "duration_ms",
                                   "run_s", "save_tr", "noise_mode", "sf", "se"]).to_csv(
        run / "raw" / "g5_jobs.csv", index=False)
    pd.DataFrame(loc_jobs, columns=["stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "duration_ms",
                                    "run_s", "save_tr", "noise_mode", "sf", "se"]).to_csv(
        run / "raw" / "local_jobs.csv", index=False)
    pd.DataFrame(jobs20, columns=["stage", "i_flex", "i_ext", "noise_seed", "dt_ms", "duration_ms",
                                  "run_s", "save_tr", "noise_mode", "sf", "se"]).to_csv(
        run / "raw" / "pt2020_jobs.csv", index=False)
    append_log(run, f"s03: {summary}")
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    main()
