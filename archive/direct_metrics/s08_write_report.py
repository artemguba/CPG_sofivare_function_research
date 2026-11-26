"""08: Illustrated report, Results/Discussion fragments, and old→new table."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from experiment.article1_direct.common import resolve_run_dir, sha256_file, write_json


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_нет данных_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        cells = [str(v).replace("\n", " ") for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_markdown(run_dir: Path) -> Path:
    s01 = _load_json(run_dir / "stats" / "01_static_map.json")
    s03 = _load_json(run_dir / "stats" / "03_transitions.json")
    s04 = _load_json(run_dir / "stats" / "04_hysteresis.json")
    s05 = _load_json(run_dir / "stats" / "05_bypass.json")
    s06 = _load_json(run_dir / "stats" / "06_onset_basin_perturb.json")
    tests = _load_json(run_dir / "qa" / "synthetic_metric_tests.json")
    env = _load_json(run_dir / "environment.json")
    perm = s04.get("permutation_mean_abs_delta_p") if isinstance(s04.get("permutation_mean_abs_delta_p"), dict) else {}
    hyst = bool(s04.get("hysteresis_detected", False))
    i50 = s06.get("onset_I50", {})
    i80 = s06.get("onset_I80", {})

    issues = pd.DataFrame(
        [
            ["Рабочий режим = M≥0.70", "M — скор классификатора, не характеристика CPG", "Многокритериальное правило по CPG и мышцам", "Карта по P(joint working)"],
            ["PLV=1 на неактивных трассах", "Постоянный сигнал даёт ложную синхронизацию", "NaN при неактивности, обрезка краёв Hilbert", "Синтетические тесты пройдены" if tests.get("passed") else "см. qa/"],
            ["Мышечная антифаза = центральная", "F_flex/F_ext не доказывают CPG", "Отдельные PLV/фаза/режим CPG и мышц", f"согласованность {s01.get('agree_rate', float('nan')):.3f}"],
            ["Гистерезис по |ΔM|", "Ветви M не есть петля режима", "up/down/sham/reset/washout, McNemar+Holm", "обнаружен" if hyst else "не обнаружен"],
            ["Бассейн = разные seed", "Seed — шум, не ансамбль НУ", "Явные V,U,I_syn,мышцы,q0", s06.get("ic_ensemble", "")],
            ["Onset первым пересечением", "Немонотонная кривая без CI", "Логистическая аппроксимация и bootstrap CI", f"I50={i50.get('I')} [{i50.get('ci_low')}, {i50.get('ci_high')}]"],
            ["T_settle = max time при неуспехе", "Подмена цензурирования", "Kaplan–Meier, неуспех цензурирован", s03.get("from_rest", {})],
            ["Граница по краю адаптивной сетки", "Нет внешних соседей", "Геометрическая граница только при success и fail соседях", f"geometric_boundary={s01.get('n_geometric_boundary')}"],
        ],
        columns=["старый расчёт", "проблема", "исправление", "новый результат"],
    )
    issues.to_csv(run_dir / "processed" / "old_to_new.csv", index=False)

    lines = [
        "# Отчёт: статья 1 по прямым характеристикам CPG и мышц",
        "",
        f"**Запуск:** `{run_dir.name}`",
        "**Область:** 0–20 пА",
        "**Основная метрика:** многокритериальный рабочий режим (активность, ≥5 циклов, PLV≥0.70, ошибка фазы относительно 180° ≤30°, чередование ≥0.75, CV ISI, удержание). **M не используется** для режима, центра, границы, T_settle, гистерезиса и главных рисунков.",
        "**Время:** последние 5 с из 10 с; отдельные протоколы — 60 с с полными окнами 5 с.",
        "",
        "## Обнаруженные проблемы",
        "",
        _md_table(issues),
        "",
        "## Синтетические тесты PLV",
        "",
        f"Пройдено: **{tests.get('passed')}**, тестов: {tests.get('tests_run')}.",
        "",
        "## Results",
        "",
        "![Рисунок 1](figures/png/fig1_direct_regime_map.png)",
        "",
        "**Рисунок 1. Прямая карта режимов.** A — вероятность совместного рабочего режима по seed. B — средняя фазовая ошибка CPG. C — фазовая ошибка мышц. D — PLV мышц. E — частота. F — CV межбурстовых интервалов. Карта не строится по M.",
        "",
        f"Точек: {s01.get('n_points')}, реализаций: {s01.get('n_seed_rows')}, точек с P≥0.80: {s01.get('n_joint_success_points_080')}. Несовпадений CPG/мышцы: {s01.get('n_mismatch_rows')}. Расхождений Hilbert vs пики ≈180°: {s01.get('n_hilbert_peak_disagree')}.",
        "",
        "![Рисунок 2](figures/png/fig2_cpg_vs_muscle.png)",
        "",
        "**Рисунок 2. Центральная и мышечная фазировка.** CPG и мышцы классифицируются раздельно. Согласие не предполагается.",
        "",
        "![Рисунок 3](figures/png/fig3_center_boundary.png)",
        "",
        "**Рисунок 3. Центр и граница.** Центр — высокая вероятность совместного успеха, малая фазовая ошибка и малая вариабельность seed, вдали от границы. Граница геометрическая по переходу вероятности и наличию успешных и неуспешных соседей.",
        "",
        "![Рисунок 4](figures/png/fig4_transitions.png)",
        "",
        f"**Рисунок 4. Переходы.** Из покоя: {s03.get('from_rest')}. Неуспешные переходы цензурированы. T_settle не заменяется максимальным временем.",
        "",
        "![Рисунок 5](figures/png/fig5_hysteresis.png)",
        "",
        f"**Рисунок 5. Гистерезис.** Нулевая гипотеза: состояние при одинаковом токе не зависит от направления. Обнаружен: **{hyst}**. Площадь петли={s04.get('loop_area_abs_dp')}; permutation p={perm.get('p')}. Если Holm-McNemar и permutation не отвергают H0, результат формулируется как отсутствие обнаруженного гистерезиса, а не как его доказательство.",
        "",
        "![Рисунок 6](figures/png/fig6_bypass_strategies.png)",
        "",
        f"**Рисунок 6. Стратегии переключения.** {s05.get('interpretation')}",
        "",
        "![Рисунок 7](figures/png/fig7_operational_boundaries.png)",
        "",
        f"**Рисунок 7. Операционные границы.** Onset I50={i50.get('I')} пА (95% bootstrap CI {i50.get('ci_low')}–{i50.get('ci_high')}); I80={i80.get('I')} пА. Бассейн построен по явному ансамблю начальных условий, не по seed. Возврат после возмущения условен на установленном исходном режиме.",
        "",
        "## Statistical analysis",
        "",
        "Доли сопровождаются интервалом Wilson. Сравнения истории — парный McNemar с поправкой Holm, Wilcoxon по фазовой ошибке, permutation-тест среднего |Δp| и площадь петли ∫|p_down−p_up| dI. Время установления — Kaplan–Meier с цензурированием. Вложенность окон в реализацию учитывается кластерным bootstrap по seed и разложением дисперсии between/within по точкам. Корреляции по строкам точка×seed не интерпретируются как независимые наблюдения.",
        "",
        "## Discussion and Limitations",
        "",
        "Высокий PLV сам по себе не означает противофазу: требуется малая ошибка относительно 180°. Мышечная противофаза не переносится автоматически на CPG. Границы 8–10 пА не утверждаются без доверительных интервалов. Если гистерезис не подтверждён прямыми метриками, методы «обхода» описываются только как изменение достижимости относительно контроля. Perturbation-оценка ненадёжна при малом числе установленных реализаций; в отчёте указано фактическое n_pre.",
        "",
        "Ограничения: сетка карты 1 пА (21×21) с добором seed на границе до 20; dt=0.1 мс фиксирован; шум тока 5% и стандартные НУ, кроме явного ансамбля бассейна. Не использовались токи >20 пА. Возврат после возмущения оценивается только при установленном режиме; точки ниже порога onset в протокол не включались.",
        "",
        "## Воспроизводимость",
        "",
        f"- python: {env.get('python', '')[:80]}",
        f"- numpy {env.get('numpy')}, scipy {env.get('scipy')}, pandas {env.get('pandas')}",
        "- команда: `python -m experiment.article1_direct.run_all --n-jobs 18`",
        "- скрипты скопированы в `scripts/`",
        "",
    ]
    path = run_dir / "Отчет_статья_1_прямые_метрики.md"
    path.write_text("\n".join(str(x) for x in lines), encoding="utf-8")

    results = run_dir / "Results.md"
    results.write_text("\n".join(lines[lines.index("## Results"): lines.index("## Statistical analysis")]), encoding="utf-8")
    (run_dir / "Statistical_analysis.md").write_text(
        "\n".join(lines[lines.index("## Statistical analysis"): lines.index("## Discussion and Limitations")]),
        encoding="utf-8",
    )
    (run_dir / "Discussion_Limitations.md").write_text(
        "\n".join(lines[lines.index("## Discussion and Limitations"): lines.index("## Воспроизводимость")]),
        encoding="utf-8",
    )
    return path


def build_docx(run_dir: Path, markdown_path: Path) -> Path | None:
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.ns import qn
        from docx.shared import Cm, Inches, Pt
    except ImportError:
        return None
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.0)
    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    for line in markdown_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith("# "):
            document.add_heading(text[2:], 0).alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif text.startswith("## "):
            document.add_heading(text[3:], 1)
        elif text.startswith("!["):
            match = re.match(r"!\[.*?\]\((.*?)\)", text)
            if match:
                img = run_dir / match.group(1)
                if img.exists():
                    p = document.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p.add_run().add_picture(str(img), width=Inches(6.4))
        else:
            document.add_paragraph(text.replace("`", ""))
    output = run_dir / "Отчет_статья_1_прямые_метрики.docx"
    document.save(output)
    return output


def checksums(run_dir: Path) -> dict:
    payload = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".png", ".pdf", ".svg", ".md"}:
            rel = path.relative_to(run_dir).as_posix()
            payload[rel] = sha256_file(path)
    write_json(run_dir / "qa" / "checksums.json", payload)
    return payload


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    md = build_markdown(run_dir)
    docx = build_docx(run_dir, md)
    checksums(run_dir)
    return {"markdown": str(md), "docx": str(docx) if docx else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None))
