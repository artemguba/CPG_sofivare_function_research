"""Methods/Results/Discussion/Limitations + ZIP (no traces)."""
from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_close.common import (
    PKG,
    PROJECT_ROOT,
    SEED_CONFIRM0,
    append_log,
    git_state,
    sha256_file,
    write_json,
)
from experiment.article1_g_close.s00_setup import current_run


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def answers(run: Path) -> dict:
    agg = pd.read_csv(run / "05_processed" / "confirm_points.csv") if (run / "05_processed" / "confirm_points.csv").exists() else pd.DataFrame()
    mc = pd.read_csv(run / "06_statistics" / "mcnemar_main.csv") if (run / "06_statistics" / "mcnemar_main.csv").exists() else pd.DataFrame()
    ident = _j(run / "06_statistics" / "identity_check.json")
    dt = _j(run / "06_statistics" / "dt_choice.json")
    synth = _j(run / "03_tests" / "phase_synth.json")
    hp = pd.read_csv(run / "06_statistics" / "hilbert_vs_peaks.csv") if (run / "06_statistics" / "hilbert_vs_peaks.csv").exists() else pd.DataFrame()
    wf = pd.read_csv(run / "06_statistics" / "waveform_compare.csv") if (run / "06_statistics" / "waveform_compare.csv").exists() else pd.DataFrame()
    lin = _j(run / "06_statistics" / "muscle_linearization.json")

    def pt(a, b):
        g = agg[(np.isclose(agg["i_flex"], a)) & (np.isclose(agg["i_ext"], b))]
        if g.empty:
            return {}
        r = g.iloc[0]
        return {"k": int(r.k_working), "n": int(r.n_ok), "p": float(r.p_working), "lo": float(r.p_w_ci_low), "hi": float(r.p_w_ci_high),
                "nominal": int(r.nominal), "C": float(r.C_median), "plv": float(r.plv_median_valid), "n_plv": int(r.n_plv_median),
                "pherr": float(r.phase_error_median_valid), "width": float(r.pulse_width_mean_ms_median)}

    asym_wins = False
    if len(mc):
        # advantage of asymmetric if p_a > p_b and holm sig for both comparisons (a = asymmetric)
        asym_wins = bool(len(mc) == 2 and (mc["p_holm"] < 0.05).all() and (mc["p_a"] > mc["p_b"]).all())
    return {
        "dt_ms": dt.get("chosen_dt_ms"), "dt_limited": dt.get("limited"),
        "synth_pass": synth.get("all_pass"), "identity_pass": ident.get("pass"),
        "identity_max_err": ident.get("max_abs_err"),
        "n_confirm_points": int(len(agg)),
        "p_50_190": pt(50, 190), "p_190_50": pt(190, 50), "p_120_120": pt(120, 120),
        "p_20_20": pt(20, 20), "p_200_200": pt(200, 200),
        "asymmetry_advantage_holm": asym_wins,
        "mcnemar": mc.to_dict("records") if len(mc) else [],
        "hilbert_vs_peaks": hp.to_dict("records") if len(hp) else [],
        "waveform": wf.to_dict("records") if len(wf) else [],
        "muscle_tf_vs_half_period": lin.get("sum_tau_vs_half_period"),
    }


def write_ms(run: Path, ans: dict) -> None:
    def kp(d, name):
        if not d:
            return f"{name}: нет данных"
        return (f"{name}: {d['k']}/{d['n']}, p̂={d['p']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}], "
                f"C̃={d['C']:.2f}, PLṼ={d['plv']:.2f} (n_valid={d['n_plv']}), |μ−180°|̃={d['pherr']:.1f}°")

    thesis = (
        "асимметрия токов при том же среднем J может восстанавливать качественное чередование"
        if ans.get("asymmetry_advantage_holm")
        else "преимущество асимметрии на J=120 не подтверждено как центральный тезис; "
             "результат — разделение высокой фазовой синхронности и функционального чередования"
    )
    methods = f"""# Методы (фрагмент)

Модель: `article1_muscle.model.static`, схема `fixed`, окно 10 с, оценка последних 5 с.
Рабочий шаг dt = {ans.get('dt_ms')} мс для всех подтверждающих точек (выбор по правилу до просмотра).
Seed 90000–90059 общие для всех точек. Пороги рабочего режима не пересматривались.
J=(I_f+I_e)/2, D=(I_f-I_e)/2. PLV и mu=arg Z по Гильберту в полосе 1–10 Гц; невалидная фаза — NaN.
Перекрытие C по нормированным 5–95 силам. Тождество C=(S-A)/(S+A) проверялось в каждом запуске.
Импульс: u>=0.25 на той же нормировке; ширина и duty по каждой мышце. Порядок максимумов: медианные задержки flex→ext и ext→flex; lead если одна короче другой более чем на 10%.
"""
    results = f"""# Результаты (фрагмент)

Сходимость: dt={ans.get('dt_ms')} мс, limited={ans.get('dt_limited')}. Синтетика фазы: pass={ans.get('synth_pass')}.
Тождество C: pass={ans.get('identity_pass')}, max |Δ|={ans.get('identity_max_err')}.

{kp(ans.get('p_20_20'), '(20,20)')}
{kp(ans.get('p_120_120'), '(120,120)')}
{kp(ans.get('p_50_190'), '(50,190)')}
{kp(ans.get('p_190_50'), '(190,50)')}
{kp(ans.get('p_200_200'), '(200,200)')}

Мак-Немар (Холм, два сравнения): {ans.get('mcnemar')}

Гильберт vs пики (ключевые точки): {ans.get('hilbert_vs_peaks')}

Форма (медианы n=60): {ans.get('waveform')}
Линеаризация vs полупериод: {ans.get('muscle_tf_vs_half_period')}
"""
    disc = f"""# Обсуждение (фрагмент)

Высокий PLV означает устойчивость разности фаз, не противофазу и не полезное чередование.
При симметричном большом токе ((120,120), (200,200)) фаза Гильберта близка к 180°, PLV высокий, но все 60 запусков нерабочие из-за перекрытия C (ширина импульса больше, чем на асимметричных точках). Это согласуется с гипотезой о расширении импульса, не доказывает её как единственную причину ветвей.
Основной вывод по данным (критерий Гильберта, заморожен до расчётов): {thesis}.
Двумерные «области» утверждаются только на фактически измеренной сетке (срез J=120 и 14 точек J=100/130, не площадь). Срез J=120 не симметричен по знаку D.
Линеаризация мышцы объясняет возможное расширение импульса; вход — MN, не I_f, I_e.
"""
    lim = """# Ограничения (фрагмент)

Неизмеренные клетки карты 0–200 не интерполировались. Пять разведочных запусков map200 не подтверждают ветви.
(36,36) чувствительна к dt; подтверждающая сетка на dt=0.025 мс, эту границу не подтверждаем.
Рабочая метка — фаза Гильберта. На ((50,190)) и ((190,50)) ошибка по максимумам циклов систематически больше (десятки градусов), бинарная метка по пикам почти не даёт рабочих запусков. Вывод об асимметрии относится к замороженному критерию Гильберта, не к пиковой фазе.
Циклы внутри запуска зависимы; единица наблюдения — seed. Порог импульса 0.20/0.30 меняет ширину, но порядок точек сохраняется.
"""
    (run / "10_manuscript" / "methods_fragment.md").write_text(methods, encoding="utf-8")
    (run / "10_manuscript" / "results_fragment.md").write_text(results, encoding="utf-8")
    (run / "10_manuscript" / "discussion_fragment.md").write_text(disc, encoding="utf-8")
    (run / "10_manuscript" / "limitations_fragment.md").write_text(lim, encoding="utf-8")
    report = f"""# Завершение статьи 1 (тема G, 12.10.2026)

Пакет `{run.name}`. dt={ans.get('dt_ms')} мс. {thesis}.

- Синтетика фазы: {ans.get('synth_pass')}
- Тождество C: {ans.get('identity_pass')}
- {kp(ans.get('p_50_190'), '(50,190)')}
- {kp(ans.get('p_120_120'), '(120,120)')}
- {kp(ans.get('p_190_50'), '(190,50)')}
- {kp(ans.get('p_200_200'), '(200,200)')}

`SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g_close.run_all --n-jobs 12`
"""
    (run / "10_manuscript" / "report.md").write_text(report, encoding="utf-8")
    (run / "final_report.md").write_text(report, encoding="utf-8")
    write_json(run / "10_manuscript" / "answers.json", ans)


def main(run_dir=None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    ans = answers(run)
    write_ms(run, ans)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for pkg in ("article1_g_close", "article1_muscle", "article1_g_ext", "article1_map200"):
        src = PROJECT_ROOT / "experiment" / pkg
        dst = run / "02_code" / "experiment" / pkg
        if not src.exists():
            continue
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=ignore)
    cmd = "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g_close.run_all --n-jobs 12\n"
    (run / "11_reproducibility" / "reproduce.md").write_text(cmd, encoding="utf-8")
    (run / "README.md").write_text("# G close-out\n\n```\n" + cmd + "```\n", encoding="utf-8")
    write_json(run / "11_reproducibility" / "seeds.json", {"confirm0": SEED_CONFIRM0})
    figs = []
    for stem in ("figG01_maps", "figG02_J120", "figG03_traces"):
        row = {"stem": stem}
        for ext in ("pdf", "svg", "png"):
            p = run / "08_figures_main" / ext / f"{stem}.{ext}"
            row[ext] = bool(p.exists() and p.stat().st_size > 0)
        row["complete"] = bool(row["pdf"] and row["svg"] and row["png"])
        figs.append(row)
    pd.DataFrame(figs).to_csv(run / "12_qa" / "figure_checklist.csv", index=False)
    zip_path = PKG / f"{run.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in run.rglob("*"):
            if f.is_file() and "traces" not in f.parts and "__pycache__" not in f.parts and f.suffix != ".pyc":
                zf.write(f, f.relative_to(run.parent))
    zinfo = {"path": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path)}
    write_json(run / "11_reproducibility" / "zip.json", zinfo)
    status = "ready_as_g_close" if all(r["complete"] for r in figs) else "incomplete"
    write_json(run / "12_qa" / "readiness.json", {"status": status, "answers": ans, "zip": zinfo})
    write_json(run / "manifest.json", {"run_id": run.name, "created_at": datetime.now(timezone.utc).isoformat()})
    write_json(run / "11_reproducibility" / "git_state.json", git_state())
    append_log(run, f"s07: status={status} sha256={zinfo['sha256']}")
    return zinfo


if __name__ == "__main__":
    main()
