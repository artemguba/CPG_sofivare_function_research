"""TZ §8: long-run stability, IC × noise reachability, perturbations with sham controls (muscle labels only)."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import (
    N_JOBS_DEFAULT,
    STATIC_SCORE_MS,
    append_log,
    holm,
    incremental_jobs,
    mcnemar_exact,
    md_table,
    paired_bootstrap_ci,
    production_dt,
    wilson_ci,
    write_json,
)
from experiment.article1_muscle.events import N_STABLE, detect_events, initial_state
from experiment.article1_muscle.metrics import segment_windows, static_score
from experiment.article1_muscle.model import Segment, ic_spec, simulate, static
from experiment.article1_muscle.s00_setup import current_run
from experiment.article1_muscle.selection import derive
from experiment.article1_muscle.survival import km_rmst

LONG_MS = 120_000.0
N_LONG = 40
SEED_LONG = 56000
N_IC, N_IC_NOISE = 25, 5
SEED_IC = 57000
PRE_MS = 20_000.0
POST_MS = 30_000.0
N_PERT = 40
SEED_PERT = 58000
KICKS = {
    "sham": {"torque": 0.0, "dur": 100.0, "dI": (0.0, 0.0)},
    "torque_0.5Nm_100ms": {"torque": 0.5, "dur": 100.0, "dI": (0.0, 0.0)},
    "torque_1.5Nm_100ms": {"torque": 1.5, "dur": 100.0, "dI": (0.0, 0.0)},
    "diff_current_+5_-5pA_500ms": {"torque": 0.0, "dur": 500.0, "dI": (5.0, -5.0)},
    "diff_current_-5_+5pA_500ms": {"torque": 0.0, "dur": 500.0, "dI": (-5.0, 5.0)},
}


def points(pp: dict) -> dict:
    return {k: (pp[k]["i_flex"], pp[k]["i_ext"]) for k in ("centre", "interior", "boundary")}


def episodes(x: np.ndarray, value: int, n: int) -> int:
    c, k = 0, 0
    for v in x:
        if v == value:
            c += 1
            if c == n:
                k += 1
        else:
            c = 0
    return k


def job_long(point: str, i_f: float, i_e: float, seed: int, dt: float) -> dict:
    r = static(i_f, i_e, seed, duration_ms=LONG_MS, dt_ms=dt, scheme="fixed")
    w = pd.DataFrame(segment_windows(r, 0.0, LONG_MS))
    ev = detect_events(w, 0.0)
    x = w["muscle_working"].to_numpy(int)
    blocks = [int(static_score(r, score_ms=10_000.0, t_end_ms=t)["muscle_working"]) for t in np.arange(20_000.0, LONG_MS + 1, 10_000.0)]
    return {"point": point, "i_flex": i_f, "i_ext": i_e, "noise_seed": seed, "dt_ms": dt, **ev, "n_stable_loss_episodes": episodes(x, 0, N_STABLE),
            "n_stable_on_episodes": episodes(x, 1, N_STABLE), "n_label_flips": int(np.sum(np.abs(np.diff(x)))), "frac_10s_blocks_working": float(np.mean(blocks)),
            "end_static_working": int(static_score(r)["muscle_working"])}


def job_ic(point: str, i_f: float, i_e: float, ic: int, seed: int, noise: float, dt: float) -> dict:
    r = static(i_f, i_e, seed, dt_ms=dt, scheme="fixed", ic_id=ic, noise_percent=noise)
    s = static_score(r)
    ev = detect_events(pd.DataFrame(segment_windows(r, 0.0, 10_000.0)), 0.0)
    return {"point": point, "i_flex": i_f, "i_ext": i_e, "ic_id": ic, "ic_family": ic_spec(ic)["family"], "noise_seed": seed, "noise_percent": noise, "dt_ms": dt,
            "reached_static": int(s["muscle_working"]), "established_in_10s": int(ev["established"]), "t_stable_ms": ev["t_stable_ms"], "freq_hz": s["freq_hz"], "plv": s["plv"]}


def job_pert(point: str, i_f: float, i_e: float, kick: str, seed: int, dt: float) -> dict:
    k = KICKS[kick]
    t0, t1 = PRE_MS, PRE_MS + k["dur"]
    dur = PRE_MS + POST_MS
    segs = [Segment(0.0, dur, i_f, i_f, i_e, i_e)]
    r = simulate(segs, dur, seed, dt_ms=dt, scheme="fixed", torque_pulses=[(t0, t1, k["torque"])] if k["torque"] else (),
                 current_pulses=[(t0, t1, *k["dI"])] if any(k["dI"]) else ())
    t = r["t_ms"]
    m_k = (t > t0) & (t <= t1)
    act_df = float(np.mean(r["I_flex"][m_k]) - i_f) if np.any(m_k) else 0.0
    act_de = float(np.mean(r["I_ext"][m_k]) - i_e) if np.any(m_k) else 0.0
    q0 = float(np.interp(t0, t, r["q"]))
    m1 = (t >= t0) & (t <= t1 + 1000.0)
    w = pd.DataFrame(segment_windows(r, 0.0, dur))
    pre = static_score(r, score_ms=STATIC_SCORE_MS, t_end_ms=t0)
    wpre = w[(w["t_start_ms"] >= t0 - STATIC_SCORE_MS) & (w["t_end_ms"] <= t0)]
    state = initial_state(int(pre["muscle_working"]), wpre)
    ov = w[(w["t_end_ms"] > t0) & (w["t_start_ms"] < t1 + 1000.0)]
    disrupted = int((ov["muscle_working"] == 0).any()) if len(ov) else 0
    post = w[w["t_start_ms"] >= t1]
    ev = detect_events(post, t1)
    return {"point": point, "i_flex": i_f, "i_ext": i_e, "kick": kick, "noise_seed": seed, "dt_ms": dt, "initial_state": state,
            "actual_torque_Nm": k["torque"], "actual_torque_impulse_Nms": k["torque"] * k["dur"] / 1000.0, "actual_dI_flex_pA": act_df, "actual_dI_ext_pA": act_de,
            "kick_dur_ms": k["dur"], "q_at_kick_rad": q0, "max_abs_dq_1s_rad": float(np.max(np.abs(r["q"][m1] - q0))),
            "disrupted": disrupted, "plv_min_overlap": float(ov["plv"].min()) if len(ov) else np.nan, "plv_pre_mean": float(wpre["plv"].mean()) if len(wpre) else np.nan,
            "phase_err_max_overlap": float(ov["phase_error_deg"].max()) if len(ov) else np.nan,
            "recovered": int(ev["established"]), "t_recover_ms": ev["t_stable_ms"], "end_working": ev["end_working"], "relapse_after": int(ev["relapse"])}


def analyse_pert(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, comp = [], []
    for (pt, kick), g in df.groupby(["point", "kick"], sort=False):
        est = g[g["initial_state"] == "work"]
        dis = est[est["disrupted"] == 1]
        kd, nd = len(dis), len(est)
        kr = int(dis["recovered"].sum())
        lo, hi = wilson_ci(kd, nd)
        rlo, rhi = wilson_ci(kr, kd)
        km = km_rmst(dis["t_recover_ms"].to_numpy(float), POST_MS)
        rows.append({"point": pt, "kick": kick, "n_runs": len(g), "n_established": nd, "n_excluded_not_established": len(g) - nd, "k_disrupted": kd, "p_disrupted": kd / nd if nd else np.nan,
                     "p_dis_ci_low": lo, "p_dis_ci_high": hi, "k_recovered_of_disrupted": kr, "p_recovered": kr / kd if kd else np.nan, "p_rec_ci_low": rlo, "p_rec_ci_high": rhi,
                     "n_censored_recovery": kd - kr, "median_t_recover_s": km["median_ms"] / 1000.0, "rmst_recover_s": km["rmst_ms"] / 1000.0,
                     "median_max_abs_dq_rad": float(g["max_abs_dq_1s_rad"].median()), "mean_actual_dI_flex": float(g["actual_dI_flex_pA"].mean()),
                     "mean_actual_dI_ext": float(g["actual_dI_ext_pA"].mean()),
                     "interpretation": ("устойчивость к данному воздействию" if kd == 0 else "")})
        sham = df[(df["point"] == pt) & (df["kick"] == "sham")].set_index("noise_seed")
    out = pd.DataFrame(rows)
    for pt, g in df.groupby("point", sort=False):
        sham = g[g["kick"] == "sham"].set_index("noise_seed")
        ps, idx_rows = [], []
        for kick in [k for k in KICKS if k != "sham"]:
            s = g[g["kick"] == kick].set_index("noise_seed")
            idx = s.index.intersection(sham.index)
            ok = idx[(s.loc[idx, "initial_state"] == "work").to_numpy() & (sham.loc[idx, "initial_state"] == "work").to_numpy()]
            a, b = s.loc[ok, "disrupted"].to_numpy(int), sham.loc[ok, "disrupted"].to_numpy(int)
            mc = mcnemar_exact(a, b)
            d, lo, hi = paired_bootstrap_ci((a - b).astype(float))
            dq = s.loc[ok, "max_abs_dq_1s_rad"].to_numpy() - sham.loc[ok, "max_abs_dq_1s_rad"].to_numpy()
            comp.append({"point": pt, "kick": kick, "n_pairs_established": len(ok), "p_disrupted_kick": a.mean() if len(a) else np.nan, "p_disrupted_sham": b.mean() if len(b) else np.nan,
                         "diff": d, "diff_ci_low": lo, "diff_ci_high": hi, "p_mcnemar": mc["p"], "median_extra_dq_vs_sham_rad": float(np.median(dq)) if len(dq) else np.nan})
            ps.append(mc["p"])
        for i, p in enumerate(holm(ps)):
            comp[-len(ps) + i]["p_holm"] = p
    return out, pd.DataFrame(comp)


def analyse_ic(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(9)
    for (pt, noise), g in df.groupby(["point", "noise_percent"], sort=False):
        k, n = int(g["reached_static"].sum()), len(g)
        lo, hi = wilson_ci(k, n)
        per_ic = g.groupby("ic_id")["reached_static"].mean()
        boots = [float(np.mean(per_ic.to_numpy()[rng.integers(0, per_ic.size, per_ic.size)])) for _ in range(2000)]
        row = {"point": pt, "noise_percent": noise, "n_runs": n, "n_ic": int(per_ic.size), "k_reached": k, "share_reached": k / n, "wilson_low": lo, "wilson_high": hi,
               "cluster_boot_low": float(np.percentile(boots, 2.5)), "cluster_boot_high": float(np.percentile(boots, 97.5)),
               "n_ic_always": int((per_ic == 1).sum()), "n_ic_never": int((per_ic == 0).sum()), "share_established_in_10s": float(g["established_in_10s"].mean())}
        if noise > 0 and 0 < k < n:
            obs = float(np.var(per_ic.to_numpy()))
            y = g["reached_static"].to_numpy()
            ic = g["ic_id"].to_numpy()
            perm = []
            for _ in range(2000):
                yp = rng.permutation(y)
                perm.append(float(np.var(pd.Series(yp).groupby(ic).mean().to_numpy())))
            row["p_ic_effect_permutation"] = float((1 + np.sum(np.asarray(perm) >= obs)) / (1 + len(perm)))
        rows.append(row)
    return pd.DataFrame(rows)


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    dt = production_dt(run)
    pp = derive(run)
    pts = points(pp)
    tgt = pp["strategy_targets"][0]
    pts_ic = {**pts, "onset_boundary": (tgt["i_flex"], tgt["i_ext"])}
    jl = [(p, *ij, SEED_LONG + s, dt) for p, ij in pts.items() for s in range(N_LONG)]
    append_log(run, f"s08: long-run {len(jl)} runs at {pts}")
    lg = incremental_jobs(jl, job_long, run / "raw" / "longrun_runs.csv", n_jobs, ("point", "noise_seed", "dt_ms"), chunk=120, key_pos=(0, 3, 4))
    ji = [(p, *ij, ic, SEED_IC + s, 0.05, dt) for p, ij in pts_ic.items() for ic in range(N_IC) for s in range(N_IC_NOISE)]
    ji += [(p, *ij, ic, SEED_IC, 0.0, dt) for p, ij in pts_ic.items() for ic in range(N_IC)]
    append_log(run, f"s08: IC × noise {len(ji)} runs at {pts_ic}")
    icd = incremental_jobs(ji, job_ic, run / "raw" / "ic_runs.csv", n_jobs, ("point", "ic_id", "noise_seed", "noise_percent", "dt_ms"), chunk=360, key_pos=(0, 3, 4, 5, 6))
    jp = [(p, *ij, k, SEED_PERT + s, dt) for p, ij in pts.items() for k in KICKS for s in range(N_PERT)]
    append_log(run, f"s08: perturbations {len(jp)} runs")
    pe = incremental_jobs(jp, job_pert, run / "raw" / "perturbation_runs.csv", n_jobs, ("point", "kick", "noise_seed", "dt_ms"), chunk=240, key_pos=(0, 3, 4, 5))

    lrows = []
    for pt, g in lg.groupby("point", sort=False):
        m, lo, hi = paired_bootstrap_ci(g["frac_working"].to_numpy())
        mb, blo, bhi = paired_bootstrap_ci(g["frac_10s_blocks_working"].to_numpy())
        est = g[g["established"] == 1]
        km = km_rmst(est["t_relapse_ms"].to_numpy(float) - est["t_stable_ms"].to_numpy(float), LONG_MS)
        k_rel = int(est["relapse"].sum())
        rlo, rhi = wilson_ci(k_rel, len(est))
        lrows.append({"point": pt, "n_seeds": len(g), "mean_frac_working_windows": m, "ci_low": lo, "ci_high": hi, "mean_frac_10s_blocks": mb, "blocks_ci_low": blo, "blocks_ci_high": bhi,
                      "n_established": len(est), "k_relapse": k_rel, "p_relapse": k_rel / len(est) if len(est) else np.nan, "p_rel_ci_low": rlo, "p_rel_ci_high": rhi,
                      "median_time_to_relapse_s": km["median_ms"] / 1000.0, "mean_stable_loss_episodes": float(g["n_stable_loss_episodes"].mean()),
                      "mean_label_flips_per_min": float(g["n_label_flips"].mean() / (LONG_MS / 60_000.0)), "p_end_static_working": float(g["end_static_working"].mean())})
    ls = pd.DataFrame(lrows)
    ics = analyse_ic(icd)
    ps, pc = analyse_pert(pe)
    ls.to_csv(run / "06_statistics" / "longrun_summary.csv", index=False)
    ics.to_csv(run / "06_statistics" / "ic_reachability.csv", index=False)
    ps.to_csv(run / "06_statistics" / "perturbation_summary.csv", index=False)
    pc.to_csv(run / "06_statistics" / "perturbation_vs_sham.csv", index=False)
    write_json(run / "06_statistics" / "stability_points.json", {"long_and_perturbation": pts, "ic": pts_ic})
    text = ["# Долговременная устойчивость, начальные условия, возмущения (только мышечные метки)\n",
            f"Точки выведены из карты: {pts}. dt = {dt} мс. Окна 2 с / 250 мс вложены и не являются независимыми наблюдениями; единица — реализация.\n",
            "## Долгие прогоны 120 с\n", md_table(ls, ".3g"),
            f"\n## Начальные условия × шум ({N_IC} НУ × {N_IC_NOISE} seed; + {N_IC} НУ без шума) — «доля достижений» мышечного режима к 10 с\n", md_table(ics, ".3g"),
            "\n## Возмущения (знаменатель восстановления = установленные ∩ нарушенные)\n", md_table(ps.drop(columns=["interpretation"]), ".3g"),
            "\n## Возмущение против sham (парные seed, точный McNemar, Холм по 4 типам воздействия внутри точки)\n", md_table(pc, ".3g")]
    (run / "06_statistics" / "stability_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    append_log(run, "s08: done\n" + ls.to_string() + "\n" + ics.to_string() + "\n" + ps[["point", "kick", "n_established", "k_disrupted", "p_disrupted", "k_recovered_of_disrupted", "median_max_abs_dq_rad"]].to_string() + "\n" + pc.to_string())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
