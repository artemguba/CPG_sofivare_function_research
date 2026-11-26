"""TZ §2: dt-convergence of the corrected scheme and the pre-registered choice of the production step."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from experiment.article1_muscle.common import (
    N_JOBS_DEFAULT,
    append_log,
    bootstrap_median_diff,
    incremental_jobs,
    md_table,
    newcombe_diff_ci,
    wilson_ci,
    write_json,
)
from experiment.article1_muscle.metrics import static_score
from experiment.article1_muscle.model import static
from experiment.article1_muscle.s00_setup import current_run

POINTS = {
    "exterior_2_2": (2.0, 2.0),
    "onset_6.25": (6.25, 6.25),
    "onset_6.5": (6.5, 6.5),
    "diag_8_8": (8.0, 8.0),
    "point_14_14": (14.0, 14.0),
    "off_10_16": (10.0, 16.0),
    "off_16_10": (16.0, 10.0),
}
DTS = (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625)
DT_REF = 0.0125
DT_CANDIDATES = (0.1, 0.05, 0.025)
SEEDS = tuple(range(50100, 50196))
LEGACY_SEEDS = SEEDS[:24]
DET_ICS = tuple(range(5))
BOUNDS = {"freq_hz": 0.15, "plv": 0.05, "phase_error_deg": 8.0, "coactivation": 0.05, "amp_rel": 0.10, "p": 0.10, "p_ci": 0.20}
KEEP = ("amp_flex", "amp_ext", "freq_hz", "freq_flex_hz", "freq_ext_hz", "plv", "phase_deg", "phase_error_deg", "phase_error_peaks_deg", "coactivation", "duty", "cv", "n_cycles", "muscle_working", "muscle_working_peaks", "fail_reasons", "invalid_reason")


def job(label: str, scheme: str, dt: float, series: str, seed: int, ic: int, i_f: float, i_e: float) -> dict:
    noise = 0.0 if series == "deterministic" else 0.05
    r = static(i_f, i_e, seed, dt_ms=dt, scheme=scheme, noise_percent=noise, ic_id=None if ic < 0 else ic)
    sc = static_score(r)
    return {"label": label, "scheme": scheme, "dt_ms": dt, "series": series, "seed": seed, "ic_id": ic, "i_flex": i_f, "i_ext": i_e,
            "rate_mn_flex_hz": r["spike_count"][4] / 10.0, **{k: sc[k] for k in KEEP}}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (lab, sch, dt), g in df[df["series"] == "noise"].groupby(["label", "scheme", "dt_ms"]):
        k, n = int(g["muscle_working"].sum()), int(len(g))
        lo, hi = wilson_ci(k, n)
        amp = 0.5 * (g["amp_flex"] + g["amp_ext"])
        rows.append({"label": lab, "scheme": sch, "dt_ms": dt, "n": n, "k": k, "p": k / n, "ci_low": lo, "ci_high": hi,
                     "amp_median": float(np.median(amp)), "freq_median": float(g["freq_hz"].median()), "plv_median": float(g["plv"].median()),
                     "phase_error_median": float(g["phase_error_deg"].median()), "coact_median": float(g["coactivation"].median()),
                     "n_valid_plv": int(g["plv"].notna().sum())})
    return pd.DataFrame(rows)


def compare(df: pd.DataFrame, ref_dt: float) -> pd.DataFrame:
    d = df[(df["series"] == "noise") & (df["scheme"] == "fixed")]
    rows = []
    for lab in POINTS:
        ref = d[(d["label"] == lab) & (d["dt_ms"] == ref_dt)]
        for dt in DTS:
            if dt == ref_dt:
                continue
            g = d[(d["label"] == lab) & (d["dt_ms"] == dt)]
            out = {"label": lab, "dt_ms": dt, "ref_dt_ms": ref_dt}
            dp, lo, hi = newcombe_diff_ci(int(g["muscle_working"].sum()), len(g), int(ref["muscle_working"].sum()), len(ref))
            out.update({"dP": dp, "dP_ci_low": lo, "dP_ci_high": hi})
            ga, ra = 0.5 * (g["amp_flex"] + g["amp_ext"]), 0.5 * (ref["amp_flex"] + ref["amp_ext"])
            m, l, h = bootstrap_median_diff(ga.to_numpy(), ra.to_numpy())
            rmed = float(np.median(ra))
            out.update({"dAmp": m, "dAmp_ci_low": l, "dAmp_ci_high": h, "dAmp_rel": m / rmed if rmed > 1e-6 else (0.0 if abs(m) < 1e-6 else np.inf)})
            for key, col in (("dFreq", "freq_hz"), ("dPLV", "plv"), ("dPhaseErr", "phase_error_deg"), ("dCoact", "coactivation")):
                m, l, h = bootstrap_median_diff(g[col].to_numpy(), ref[col].to_numpy())
                out.update({key: m, f"{key}_ci_low": l, f"{key}_ci_high": h})
            rows.append(out)
    c = pd.DataFrame(rows)

    def ok(v, b):
        return (not np.isfinite(v)) or abs(v) < b

    c["pass_freq"] = [ok(v, BOUNDS["freq_hz"]) for v in c["dFreq"]]
    c["pass_plv"] = [ok(v, BOUNDS["plv"]) for v in c["dPLV"]]
    c["pass_phase"] = [ok(v, BOUNDS["phase_error_deg"]) for v in c["dPhaseErr"]]
    c["pass_coact"] = [ok(v, BOUNDS["coactivation"]) for v in c["dCoact"]]
    c["pass_amp"] = [ok(v, BOUNDS["amp_rel"]) for v in c["dAmp_rel"]]
    c["pass_p"] = (c["dP"].abs() < BOUNDS["p"]) & (c["dP_ci_low"] > -BOUNDS["p_ci"]) & (c["dP_ci_high"] < BOUNDS["p_ci"])
    c["pass_all"] = c[[x for x in c.columns if x.startswith("pass_") and x != "pass_all"]].all(axis=1)
    return c


def main(n_jobs: int = N_JOBS_DEFAULT) -> None:
    run = current_run()
    out = run / "04_numerics"
    jobs = [(lab, "fixed", dt, "noise", s, -1, *ij) for lab, ij in POINTS.items() for dt in DTS for s in SEEDS]
    jobs += [(lab, "fixed", dt, "deterministic", 50000, ic, *ij) for lab, ij in POINTS.items() for dt in DTS for ic in DET_ICS]
    jobs += [(lab, "legacy", dt, "noise", s, -1, *ij) for lab, ij in POINTS.items() for dt in DTS for s in LEGACY_SEEDS]
    append_log(run, f"s02: convergence {len(jobs)} runs")
    df = incremental_jobs(jobs, job, run / "raw" / "convergence_runs.csv", n_jobs, ("label", "scheme", "dt_ms", "series", "seed", "ic_id"), chunk=360)
    summ = summarize(df)
    summ.to_csv(out / "convergence_summary.csv", index=False)
    det = df[df["series"] == "deterministic"].groupby(["label", "dt_ms"]).agg(k=("muscle_working", "sum"), n=("muscle_working", "size"), freq=("freq_hz", "median"), amp=("amp_flex", "median")).reset_index()
    det.to_csv(out / "convergence_deterministic.csv", index=False)
    comp = compare(df, DT_REF)
    comp.to_csv(out / "convergence_vs_ref_0.0125.csv", index=False)
    comp2 = compare(df, 0.00625)
    comp2.to_csv(out / "convergence_vs_ref_0.00625.csv", index=False)
    verdict = {}
    for dt in DT_CANDIDATES:
        g = comp[comp["dt_ms"] == dt]
        verdict[str(dt)] = {"pass_all_points": bool(g["pass_all"].all()), "failing": g.loc[~g["pass_all"], "label"].tolist(),
                            "failing_criteria": {r["label"]: [c for c in g.columns if c.startswith("pass_") and c != "pass_all" and not r[c]] for _, r in g[~g["pass_all"]].iterrows()}}
    chosen = max([dt for dt in DT_CANDIDATES if verdict[str(dt)]["pass_all_points"]], default=None)
    ref_ok = bool(comp[comp["dt_ms"] == 0.00625]["pass_all"].all())
    result = {"rule": "наибольший dt из {0.1, 0.05, 0.025}, проходящий все практические границы во всех точках против dt=0.0125", "bounds": BOUNDS,
              "verdict_by_dt": verdict, "chosen_dt_ms": chosen, "reference_0.0125_vs_0.00625_pass": ref_ok,
              "blocked": chosen is None}
    write_json(run / "06_statistics" / "dt_choice.json", result)
    fx = summ[summ["scheme"] == "fixed"].copy()
    lg = summ[summ["scheme"] == "legacy"].copy()
    lines = ["# Сходимость по dt (исправленная схема `fixed`; для сравнения — исходная `legacy`)\n",
             f"96 seed (шум 5%) на точку и шаг + детерминированная серия (шум 0, 5 НУ). Эталон правила: dt = {DT_REF} мс; доп. проверка 0,00625 мс.\n",
             "## P(muscle_working) и медианы, схема fixed\n",
             md_table(fx[["label", "dt_ms", "k", "n", "p", "ci_low", "ci_high", "amp_median", "freq_median", "plv_median", "phase_error_median", "coact_median"]], ".3g"),
             "\n## Схема legacy (24 seed)\n",
             md_table(lg[["label", "dt_ms", "k", "n", "p", "amp_median", "freq_median", "plv_median"]], ".3g"),
             "\n## Разности с эталоном 0,0125 мс (fixed)\n",
             md_table(comp[["label", "dt_ms", "dP", "dP_ci_low", "dP_ci_high", "dAmp_rel", "dFreq", "dPLV", "dPhaseErr", "dCoact", "pass_all"]], ".3g"),
             "\n## Разности с 0,00625 мс (fixed)\n",
             md_table(comp2[["label", "dt_ms", "dP", "dP_ci_low", "dP_ci_high", "dAmp_rel", "dFreq", "dPLV", "pass_all"]], ".3g"),
             "\n## Решение\n",
             f"- Выбранный рабочий шаг: **{chosen} мс**" if chosen else "- **Ни один шаг не прошёл правило — сильные выводы блокируются.**",
             f"- Проверка эталона (0,0125 против 0,00625): {'пройдена' if ref_ok else 'НЕ пройдена'}",
             *[f"- dt={k}: {'проходит' if v['pass_all_points'] else 'не проходит: ' + str(v['failing_criteria'])}" for k, v in verdict.items()]]
    (out / "convergence.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    append_log(run, f"s02: chosen dt={chosen}; verdict={verdict}; ref check={ref_ok}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else N_JOBS_DEFAULT)
