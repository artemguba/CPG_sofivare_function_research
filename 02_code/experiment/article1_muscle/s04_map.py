"""TZ §4: static muscle map 0–20 pA, region classes, sensitivity, fine diagonal onset."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import (
    N_JOBS_DEFAULT,
    P_NOMINAL,
    SENSITIVITY,
    STATIC_MS,
    THRESHOLDS,
    append_log,
    incremental_jobs,
    md_table,
    production_dt,
    wilson_ci,
    write_json,
)
from experiment.article1_muscle.metrics import classify, static_score
from experiment.article1_muscle.model import static
from experiment.article1_muscle.s00_setup import current_run

GRID = np.arange(0.0, 20.0 + 1e-9, 1.0)
SEED0_MAP = 51000
N_FIRST, N_MAX = 12, 60
DIAG = np.round(np.arange(4.0, 9.0 + 1e-9, 0.1), 2)
SEED0_DIAG = 52000
N_DIAG = 60
ALT_BAND = (1.0, 7.5)
METRIC_COLS = ("amp_flex", "amp_ext", "active_both", "n_cycles", "freq_hz", "freq_flex_hz", "freq_ext_hz", "freq_diff_hz", "cv", "plv", "phase_deg", "phase_error_deg",
               "phase_peaks_deg", "phase_error_peaks_deg", "duty", "coactivation", "invalid_reason", "hilbert_peak_angle_disagree", "muscle_working", "fail_reasons", "muscle_working_peaks")


def score_all(r: dict) -> dict:
    sc = static_score(r)
    out = {k: sc[k] for k in METRIC_COLS}
    out["mw_win3s"] = static_score(r, score_ms=3000.0)["muscle_working"]
    out["mw_win8s"] = static_score(r, score_ms=8000.0)["muscle_working"]
    out["mw_band_1_7.5"] = static_score(r, band=ALT_BAND)["muscle_working"]
    return out


def job_map(grid: str, i_f: float, i_e: float, seed: int, dt: float) -> dict:
    r = static(i_f, i_e, seed, dt_ms=dt, scheme="fixed")
    return {"grid": grid, "i_flex": i_f, "i_ext": i_e, "noise_seed": seed, "dt_ms": dt, "duration_ms": STATIC_MS, **score_all(r)}


def reclassify(df: pd.DataFrame, thr: dict, ncyc: int = THRESHOLDS["n_cycles_static"]) -> np.ndarray:
    return np.array([classify(r, ncyc, thr)["muscle_working"] for r in df.to_dict(orient="records")], dtype=int)


def aggregate(df: pd.DataFrame, label_col: str = "muscle_working") -> pd.DataFrame:
    rows = []
    for (i_f, i_e), g in df.groupby(["i_flex", "i_ext"]):
        k, n = int(g[label_col].sum()), int(len(g))
        lo, hi = wilson_ci(k, n)
        act = g[g["active_both"] == 1]
        val = g[g["plv"].notna()]
        amp = 0.5 * (act["amp_flex"] + act["amp_ext"])
        rows.append({"i_flex": i_f, "i_ext": i_e, "n_runs": n, "n_active": int(len(act)), "n_valid_phase": int(len(val)), "k_working": k, "p": k / n, "ci_low": lo, "ci_high": hi,
                     "amp_median": float(amp.median()) if len(act) else np.nan, "freq_median": float(act["freq_hz"].median()) if len(act) else np.nan,
                     "plv_median": float(val["plv"].median()) if len(val) else np.nan, "phase_error_median": float(val["phase_error_deg"].median()) if len(val) else np.nan,
                     "duty_median": float(act["duty"].median()) if len(act) else np.nan, "coact_median": float(act["coactivation"].median()) if len(act) else np.nan,
                     "cv_median": float(act["cv"].median()) if len(act) else np.nan,
                     "hilbert_peak_label_change": int((g["muscle_working"] != g["muscle_working_peaks"]).sum())})
    return pd.DataFrame(rows)


def classes(agg: pd.DataFrame) -> pd.DataFrame:
    a = agg.copy()
    a["nominal"] = (a["p"] >= P_NOMINAL).astype(int)
    a["strict_core"] = (a["ci_low"] >= P_NOMINAL).astype(int)
    key = {(r.i_flex, r.i_ext): r for r in a.itertuples()}
    step = float(np.min(np.diff(np.unique(a["i_flex"])))) if a["i_flex"].nunique() > 1 else 1.0
    non_nom = a.loc[a["nominal"] == 0, ["i_flex", "i_ext"]].to_numpy()

    def neigh(i, j):
        return [key.get((round(i + di * step, 6), round(j + dj * step, 6))) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]

    cls, dist = [], []
    for r in a.itertuples():
        nb = [x for x in neigh(r.i_flex, r.i_ext) if x is not None]
        d = float(np.min(np.hypot(non_nom[:, 0] - r.i_flex, non_nom[:, 1] - r.i_ext))) if non_nom.size else np.inf
        dist.append(d if r.nominal else 0.0)
        if r.p <= 0.05:
            c = "exterior"
        elif (r.nominal and any(x.nominal == 0 for x in nb)) or (0.2 < r.p < 0.8):
            c = "boundary"
        elif r.strict_core and len(nb) == 8 and all(x.strict_core for x in nb):
            c = "interior"
        elif r.strict_core:
            c = "core_edge"
        elif r.nominal:
            c = "nominal_other"
        else:
            c = "low"
        cls.append(c)
    a["region_class"] = cls
    a["dist_to_non_nominal"] = dist
    core = a[a["strict_core"] == 1]
    a["center"] = 0
    if len(core):
        best = core.sort_values(["dist_to_non_nominal", "p"], ascending=[False, False]).iloc[0]
        a.loc[(a["i_flex"] == best["i_flex"]) & (a["i_ext"] == best["i_ext"]), "center"] = 1
    return a


def sensitivity(df: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    rows = []
    variants = {f"plv_{v}": {"plv": v} for v in SENSITIVITY["plv"]}
    variants.update({f"phase_{v:g}": {"phase_error_deg": v} for v in SENSITIVITY["phase_error_deg"]})
    variants.update({f"coact_{v}": {"coactivation_max": v} for v in SENSITIVITY["coactivation_max"]})
    variants.update({f"amp_{v}": {"amp_min": v} for v in (0.05, 0.10, 0.20)})
    labels = {name: reclassify(df, thr) for name, thr in variants.items()}
    labels.update({"window_3s": df["mw_win3s"].to_numpy(int), "window_8s": df["mw_win8s"].to_numpy(int), "band_1_7.5Hz": df["mw_band_1_7.5"].to_numpy(int),
                   "phase_by_peaks": df["muscle_working_peaks"].to_numpy(int)})
    for name, lab in labels.items():
        d = df.assign(lab=lab)
        ag = aggregate(d, "lab")
        rows.append({"variant": name, "n_nominal": int((ag["p"] >= P_NOMINAL).sum()), "n_strict_core": int((ag["ci_low"] >= P_NOMINAL).sum()),
                     "n_points": len(ag), "n_runs_label_changed_vs_primary": int((lab != df["muscle_working"].to_numpy(int)).sum()), "n_runs": len(df),
                     "p_14_14": float(ag.loc[(ag["i_flex"] == 14) & (ag["i_ext"] == 14), "p"].iloc[0]) if ((ag["i_flex"] == 14) & (ag["i_ext"] == 14)).any() else np.nan})
    return pd.DataFrame(rows)


def onset_analysis(diag: pd.DataFrame) -> dict:
    ag = aggregate(diag).sort_values("i_flex")
    p = ag["p"].to_numpy()
    drops = []
    for i in range(1, len(ag)):
        if ag["ci_high"].iloc[i] < ag["ci_low"].iloc[:i].max():
            drops.append(float(ag["i_flex"].iloc[i]))
    out = {"monotone": len(drops) == 0, "non_monotone_points": drops}
    first_half = ag[ag["p"] >= 0.5]
    out["first_I_p_ge_0.5"] = float(first_half["i_flex"].iloc[0]) if len(first_half) else None
    first_core = ag[ag["ci_low"] >= P_NOMINAL]
    out["first_I_ci_low_ge_0.8"] = float(first_core["i_flex"].iloc[0]) if len(first_core) else None
    last_zero = ag[(ag["i_flex"] < (out["first_I_p_ge_0.5"] or 99)) & (ag["k_working"] == 0)]
    out["last_I_zero_before_onset"] = float(last_zero["i_flex"].iloc[-1]) if len(last_zero) else None
    win = diag[(diag["i_flex"] >= 5.5) & (diag["i_flex"] <= 7.5)]
    agw = ag[(ag["i_flex"] >= 5.5) & (ag["i_flex"] <= 7.5)]
    mono_local = all(agw["ci_high"].iloc[i] >= agw["ci_low"].iloc[:i].max() for i in range(1, len(agw)))
    out["local_window_pA"] = [5.5, 7.5]
    out["local_monotone"] = bool(mono_local)
    if mono_local and agw["p"].min() < 0.5 < agw["p"].max():
        from scipy.optimize import curve_fit

        def logi(x, x0, s):
            return 1.0 / (1.0 + np.exp(-(x - x0) / s))

        def fit(d):
            g = d.groupby("i_flex")["muscle_working"].mean()
            try:
                (x0, s), _ = curve_fit(logi, g.index.to_numpy(), g.to_numpy(), p0=[6.0, 0.1], bounds=([5.5, 0.005], [7.5, 2.0]))
                return x0, s
            except Exception:
                return np.nan, np.nan

        x0, s = fit(win)
        rng = np.random.default_rng(11)
        boots = []
        groups = {i: g for i, g in win.groupby("i_flex")}
        for _ in range(1000):
            res = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups.values()])
            boots.append(fit(res)[0])
        boots = np.asarray(boots)
        boots = boots[np.isfinite(boots)]
        out.update({"local_logistic_I50": float(x0), "local_logistic_scale": float(s), "I50_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]})
    return out


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    dt = production_dt(run)
    raw = run / "raw" / "map_runs.csv"
    pts = [(float(a), float(b)) for a in GRID for b in GRID]
    jobs = [("main", a, b, SEED0_MAP + s, dt) for a, b in pts for s in range(N_FIRST)]
    append_log(run, f"s04: map stage 1, {len(jobs)} runs, dt={dt}")
    df = incremental_jobs(jobs, job_map, raw, n_jobs, ("grid", "i_flex", "i_ext", "noise_seed", "dt_ms"), chunk=720)
    ag = aggregate(df[df["grid"] == "main"])
    need = ag[((ag["p"] > 0.05) & (ag["p"] < 0.95)) | ((ag["ci_high"] - ag["ci_low"]) / 2 > 0.10)]
    jobs2 = [("main", r.i_flex, r.i_ext, SEED0_MAP + s, dt) for r in need.itertuples() for s in range(N_FIRST, N_MAX)]
    append_log(run, f"s04: adaptive top-up for {len(need)} points, {len(jobs2)} runs")
    df = incremental_jobs(jobs + jobs2, job_map, raw, n_jobs, ("grid", "i_flex", "i_ext", "noise_seed", "dt_ms"), chunk=720)
    m = df[df["grid"] == "main"]
    agg = classes(aggregate(m))
    agg.to_csv(run / "05_processed" / "map_muscle.csv", index=False)
    sens = sensitivity(m, agg)
    sens.to_csv(run / "06_statistics" / "map_sensitivity.csv", index=False)

    jobs_dt = [("dt0.1", a, b, SEED0_MAP + s, 0.1) for a, b in pts for s in range(24)]
    append_log(run, f"s04: dt sensitivity map (dt=0.1, fixed≡original), {len(jobs_dt)} runs")
    df_dt = incremental_jobs(jobs_dt, job_map, run / "raw" / "map_runs_dt0.1.csv", n_jobs, ("grid", "i_flex", "i_ext", "noise_seed", "dt_ms"), chunk=720)
    agg_dt = classes(aggregate(df_dt))
    agg_dt.to_csv(run / "05_processed" / "map_muscle_dt0.1.csv", index=False)

    jd = [("diag", float(i), float(i), SEED0_DIAG + s, dt) for i in DIAG for s in range(N_DIAG)]
    append_log(run, f"s04: fine diagonal {len(jd)} runs")
    diag = incremental_jobs(jd, job_map, run / "raw" / "diagonal_runs.csv", n_jobs, ("grid", "i_flex", "i_ext", "noise_seed", "dt_ms"), chunk=720)
    dag = aggregate(diag)
    dag.to_csv(run / "05_processed" / "diagonal_onset.csv", index=False)
    onset = onset_analysis(diag)

    summary = {
        "dt_ms": dt, "n_points": len(agg), "n_runs": int(len(m)), "n_runs_per_point": [int(agg["n_runs"].min()), int(agg["n_runs"].max())],
        "n_nominal": int(agg["nominal"].sum()), "n_strict_core": int(agg["strict_core"].sum()),
        "classes": agg["region_class"].value_counts().to_dict(),
        "center": agg.loc[agg["center"] == 1, ["i_flex", "i_ext", "p", "ci_low", "dist_to_non_nominal"]].to_dict(orient="records"),
        "point_14_14": agg.loc[(agg["i_flex"] == 14) & (agg["i_ext"] == 14), ["k_working", "n_runs", "p", "ci_low", "ci_high", "region_class"]].to_dict(orient="records"),
        "dt0.1_n_nominal": int(agg_dt["nominal"].sum()), "dt0.1_n_strict_core": int(agg_dt["strict_core"].sum()),
        "hilbert_vs_peaks_label_changes": int((m["muscle_working"] != m["muscle_working_peaks"]).sum()),
        "hilbert_peaks_angle_disagree_gt35": int(m["hilbert_peak_angle_disagree"].sum()),
        "onset": onset,
        "diag_points": dag[["i_flex", "k_working", "n_runs", "p", "ci_low", "ci_high"]].to_dict(orient="records"),
    }
    write_json(run / "06_statistics" / "map_summary.json", summary)
    lines = ["# Статическая карта мышечного выхода\n", f"dt = {dt} мс (схема fixed), 10 с, оценка по последним 5 с. Точек {len(agg)}, прогонов {len(m)}.\n",
             f"- Номинальная область (p̂ ≥ 0,8): **{summary['n_nominal']}** точек; строгое ядро (нижняя граница Уилсона ≥ 0,8): **{summary['n_strict_core']}**.",
             f"- Классы: {summary['classes']}", f"- Центр (выведен из карты): {summary['center']}", f"- (14,14) пА: {summary['point_14_14']}",
             f"- Карта при dt = 0,1 мс (исходная модель, 24 seed): номинальная {summary['dt0.1_n_nominal']}, строгое ядро {summary['dt0.1_n_strict_core']}.",
             f"- Изменения бинарной метки при замене фазы Гильберта на пиковую: {summary['hilbert_vs_peaks_label_changes']} из {len(m)} прогонов; угловое расхождение > 35°: {summary['hilbert_peaks_angle_disagree_gt35']}.",
             "\n## Чувствительность\n", md_table(sens, ".3g"), "\n## Тонкая диагональ (60 seed на точку)\n", f"{onset}\n",
             md_table(dag[["i_flex", "k_working", "n_runs", "p", "ci_low", "ci_high", "freq_median", "plv_median", "phase_error_median"]], ".3g")]
    (run / "06_statistics" / "map_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    append_log(run, f"s04: nominal={summary['n_nominal']} strict={summary['n_strict_core']} center={summary['center']} 14_14={summary['point_14_14']} onset={onset}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
