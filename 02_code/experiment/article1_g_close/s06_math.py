"""Overlap identity, muscle linearization, pulse-width illustration."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiment.article1_g_close.common import append_log, write_json
from experiment.article1_g_close.s00_setup import current_run
from experiment.article1_g_close.scoring import _norm01, overlap_identity
from experiment.article1_muscle.metrics import Segment


def pulse_illustration() -> pd.DataFrame:
    t = np.linspace(0, 1, 2000)
    rows = []
    for w in (0.15, 0.25, 0.40, 0.55, 0.65, 0.75):
        u = ((t % 1.0) < w).astype(float)
        v = ((((t + 0.5) % 1.0) < w)).astype(float)
        ident = overlap_identity(u, v)
        rows.append({"width_frac": w, "phase": "antiphase_half_period", **ident, "illustration": 1})
    return pd.DataFrame(rows)


def muscle_tf() -> dict:
    """Parameters from fullsys + SimpleAdaptedMuscle as used in the kernel.

    Code (dt in ms, rates in 1/ms):
        dC_n/dt = w u_MN - C_n / tau_c
        x = C_n^m / (C_n^m + k^m)
        dF/dt = A N x - F / tau_1
    u_MN is motoneuron output, not I_f / I_e.
    """
    tau_c_ms, tau_1_ms = 39.0, 21.0
    w, A, N, m, k = 0.5, 0.0074, 50.0, 2.5, 0.75
    # linearization at C_n0 > 0: dx/dCn = m k^m C^{m-1} / (C^m + k^m)^2
    return {
        "tau_c_ms": tau_c_ms, "tau_1_ms": tau_1_ms, "w": w, "A": A, "N": N, "m": m, "k": k,
        "H_Cn": "w / (s + 1/tau_c)", "H_F": "(A N x'(Cn0)) / (s + 1/tau_1) * H_Cn",
        "sum_tau_ms": tau_c_ms + tau_1_ms,
        "note": "Input is MN output u, not applied current. Does not by itself explain J–D branches.",
    }


def measured_half_periods(run) -> dict:
    p = run / "06_statistics" / "waveform_compare.csv"
    if not p.exists():
        p2 = run / "05_processed" / "confirm_points.csv"
        if not p2.exists():
            return {}
        agg = pd.read_csv(p2)
        out = {}
        for a, b, name in ((120, 120, "sym120"), (50, 190, "flex_heavy"), (190, 50, "ext_heavy"), (200, 200, "sym200")):
            g = agg[(np.isclose(agg["i_flex"], a)) & (np.isclose(agg["i_ext"], b))]
            if g.empty:
                continue
            f = float(g["freq_median"].iloc[0])
            out[name] = {"i_flex": a, "i_ext": b, "freq_hz": f, "half_period_ms": 500.0 / f if f > 0 else None}
        return out
    wf = pd.read_csv(p)
    out = {}
    names = {(120.0, 120.0): "sym120", (50.0, 190.0): "flex_heavy", (190.0, 50.0): "ext_heavy", (200.0, 200.0): "sym200"}
    for _, r in wf.iterrows():
        key = names.get((float(r["i_flex"]), float(r["i_ext"])))
        if key:
            out[key] = {
                "i_flex": float(r["i_flex"]), "i_ext": float(r["i_ext"]),
                "freq_hz": float(r["freq_hz"]), "half_period_ms": float(r["half_period_ms"]),
                "pulse_width_mean_ms": float(np.nanmean([r["pulse_width_flex_ms"], r["pulse_width_ext_ms"]])),
            }
    return out


def main() -> None:
    run = current_run()
    ill = pulse_illustration()
    ill.to_csv(run / "06_statistics" / "pulse_illustration.csv", index=False)
    tf = muscle_tf()
    meas = measured_half_periods(run)
    tf["measured_half_period"] = meas
    tf["sum_tau_vs_half_period"] = {
        name: None if not v.get("half_period_ms") else {
            "half_period_ms": v["half_period_ms"],
            "sum_tau_ms": tf["sum_tau_ms"],
            "ratio_tau_over_half": tf["sum_tau_ms"] / v["half_period_ms"],
        }
        for name, v in meas.items()
    }
    write_json(run / "06_statistics" / "muscle_linearization.json", tf)
    def _hp(name):
        v = meas.get(name) or {}
        f, h = v.get("freq_hz"), v.get("half_period_ms")
        if f is None or h is None or not np.isfinite(f):
            return "нет данных"
        return f"{f:.2f} Гц, полупериод {h:.1f} мс (60 мс / T/2 = {60.0 / h:.2f})"
    text = rf"""# Математический вывод (статья 1)

## 1. Перекрытие и дифференциальная активность

Нормированные сигналы \(u,v\in[0,1]\) — те же, что в коде (`percentile 5–95` по сглаженной силе).
\[
S=\langle u+v\rangle,\qquad A=\langle|u-v|\rangle.
\]
Тождества \(\min(u,v)=\frac{{u+v-|u-v|}}{{2}}\), \(\max(u,v)=\frac{{u+v+|u-v|}}{{2}}\) дают
\[
C=\frac{{\langle\min(u,v)\rangle}}{{\langle\max(u,v)\rangle}}=\frac{{S-A}}{{S+A}},\qquad \frac{{A}}{{S}}=\frac{{1-C}}{{1+C}}.
\]
Критерий \(C\le 0{{,}}25\) эквивалентен \(A/S\ge 0{{,}}60\). \(A/S\) не новая метрика.
Численная проверка по каждому запуску: `06_statistics/identity_check.json`.

## 2. Мышечная подсистема (как в ядре)

\[
\frac{{dC_n}}{{dt}}=w\,u_{{\mathrm{{MN}}}}-\frac{{C_n}}{{\tau_c}},\quad
x=\frac{{C_n^m}}{{C_n^m+k^m}},\quad
\frac{{dF}}{{dt}}=ANx-\frac{{F}}{{\tau_1}}.
\]
\(\tau_c=39\) мс, \(\tau_1=21\) мс, \(w=0.5\), \(A=0.0074\), \(N=50\), \(m=2.5\), \(k=0.75\).
Стационар при постоянном \(u\): \(C_n^*=w\tau_c u\), \(F^*=AN\tau_1 x(C_n^*)\).
Линеаризация: два последовательных звена с постоянными \(\tau_c\) и \(\tau_1\) (сумма 60 мс).
Измеренный полупериод (медиана confirm, n=60): (120,120) {_hp("sym120")}; (50,190) {_hp("flex_heavy")}; (190,50) {_hp("ext_heavy")}; (200,200) {_hp("sym200")}.
Сумма постоянных 60 мс того же порядка, что и полупериод: низкочастотная фильтрация MN-заряда может расширять импульс силы.
**Вход — выход мотонейрона, не ток \(I_f,I_e\).** Без связи ток→MN эта линеаризация не доказывает появление ветвей на карте токов.

## 3. Иллюстрация (не замена расчётов)

Два прямоугольных противофазных импульса ширины \(w\) (доля периода): при \(w\le 0.5\) перекрытие нулевое; при \(w>0.5\) \(C=2w-1\) при \(\mu=180^\circ\). При \(w=0.65\) уже \(C=0.30>0.25\). См. `pulse_illustration.csv`. Это иллюстрация, не замена непрерывных сигналов модели.
"""
    (run / "10_manuscript" / "math_derivation.md").write_text(text, encoding="utf-8")
    append_log(run, "s06: math derivation + pulse illustration + muscle TF")


if __name__ == "__main__":
    main()
