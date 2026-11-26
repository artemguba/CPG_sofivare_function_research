"""Assemble the corrected Russian report with five figures and captions."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from experiment.article1_additional.common import resolve_run_dir


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _f(value, digits=3) -> str:
    try:
        return f"{float(value):.{digits}f}".replace(".", ",")
    except (TypeError, ValueError):
        return "н/д"


def _corr(payload: dict, metric: str) -> dict:
    for row in payload.get("correlations_M_vs_direct", []):
        if row.get("metric") == metric:
            return row
    return {}


def build_markdown(run_dir: Path) -> Path:
    train = _json(run_dir / "stats" / "00_corrected_metric_training.json")
    static = _json(run_dir / "stats" / "01_corrected_static_map.json")
    direct = _json(run_dir / "stats" / "02_direct_metrics.json")
    robust = _json(run_dir / "stats" / "03_corrected_robustness.json")
    reach = _json(run_dir / "stats" / "04_reachability.json")
    hyst = _json(run_dir / "stats" / "05_hysteresis_sweep_rate.json")
    stability = _json(run_dir / "stats" / "06_stability.json")

    regions = {row["region_class"]: row for row in robust.get("by_region", [])}
    frequency = _corr(direct, "freq_mean_hz")
    phase = _corr(direct, "phase_peaks_abs_from_180")
    duty = _corr(direct, "duty_mean")
    agreement = direct.get("agreement_M_ge_070_vs_direct_antiphase", {})
    widths = hyst.get("mean_abs_delta_by_hold", [])
    width_text = "; ".join(
        f"{_f(row['hold_ms'] / 1000, 1)} с: {_f(row['mean'])}" for row in widths
    )

    lines = [
        "# Исправленный отчёт по дополнительному анализу для статьи 1",
        "",
        f"**Запуск:** `{run_dir.name}`  ",
        "**Область:** 0–20 пА  ",
        "**Основные исправления:** корректная циркулярная фаза; относительный лаг пиков; "
        "неактивный PLV = NaN; обучение только в 0–20 пА; CV по амплитуде; "
        "отдельные модели для окон 5 с и 2 с; обязательные физические критерии "
        "мышечного PLV≥0,70 и |фаза−180°|≤30°.",
        "",
        "## Контроль метрики M",
        "",
        f"- Статическая модель: n={train['static']['n']}, OOF AUC={_f(train['static']['oof_auc'])}, "
        f"accuracy при M≥0,70={_f(train['static']['oof_accuracy_070'])}.",
        f"- Динамическая модель: n={train['dynamic']['n']} окон, "
        f"OOF AUC={_f(train['dynamic']['oof_auc'])}, "
        f"accuracy при M≥0,70={_f(train['dynamic']['oof_accuracy_070'])}.",
        "- M остаётся классификационным скором HistGB, а не биологической вероятностью.",
        "",
        "## 1. M и прямые метрики ритма",
        "",
        "![Рисунок 1](figures/png/fig1_M_validation.png)",
        "",
        "**Рисунок 1. Проверка исправленного M прямыми метриками.** "
        "**A** — статическая карта M; белая окантовка показывает M≥0,70. "
        "**B** — M и коэффициент заполнения. **C** — M и частота бурстов. "
        "**D** — M и отклонение исправленной фазы по пикам от 180°; вертикальный пунктир — 30°.",
        "",
        f"Исследовано {direct['n_points']} точек × {direct['n_seeds']} реализаций "
        f"({direct['n_rows']} наблюдений). Корреляции Спирмена: частота ρ={_f(frequency.get('spearman_rho'))}, "
        f"duty cycle ρ={_f(duty.get('spearman_rho'))}, "
        f"|фаза−180°| ρ={_f(phase.get('spearman_rho'))}. "
        f"Согласие M≥0,70 с независимым комбинированным критерием anti-phase: "
        f"{_f(agreement.get('agreement'))}.",
        "",
        "## 2. Центр и граница",
        "",
        "![Рисунок 2](figures/png/fig2_center_vs_boundary.png)",
        "",
        "**Рисунок 2. Робастность статической области M≥0,70.** "
        "**A** — распределения M по классам пространства. "
        "**B** — короткий M и среднее M по согласованным 5-секундным окнам длинной реализации. "
        "**C** — внутриточечное SD M и расстояние до центроида.",
        "",
        f"Исправленная L2-карта содержит {static['L2_n']} точек, из них "
        f"{static['L2_primary_070']} имеют M≥0,70. "
        f"Доля реализаций, где все 5-секундные окна прошли порог: "
        f"центр {_f(regions.get('center', {}).get('all_windows_pass_rate'))}, "
        f"граница {_f(regions.get('boundary', {}).get('all_windows_pass_rate'))}. "
        f"Среднее временное SD: центр {_f(regions.get('center', {}).get('mean_temporal_sd'))}, "
        f"граница {_f(regions.get('boundary', {}).get('mean_temporal_sd'))}.",
        "",
        "## 3. Динамическая достижимость",
        "",
        "![Рисунок 3](figures/png/fig3_dynamic_reachability.png)",
        "",
        "**Рисунок 3. Достижимость по исправленной 2-секундной модели.** "
        "**A** — доля успешных направленных переходов. "
        "**B** — индивидуальные времена установления из покоя; серые точки цензурированы. "
        "**C** — доля успеха из покоя.",
        "",
        f"Из покоя: n={reach['from_rest_n']}, общая доля успеха "
        f"{_f(reach['from_rest_success_rate'])}. Парные переходы: n={reach['pair_n']}, "
        f"доля успеха {_f(reach['pair_success_rate'])}; при успешной предкондиции "
        f"{_f(reach['pair_success_given_precondition'])}. T_settle не имитировался и оставлен цензурированным.",
        "",
        "## 4. Скорость развёртки",
        "",
        "![Рисунок 4](figures/png/fig4_hysteresis_sweep_rate.png)",
        "",
        "**Рисунок 4. Зависимость ветвей 0–20–0 пА от длительности ступени.** "
        "**A** — средние восходящие и нисходящие ветви. "
        "**B** — ΔM=M_down−M_up при одинаковом токе. "
        "**C** — среднее |ΔM| каждой реализации.",
        "",
        f"Среднее |ΔM|: {width_text}. Эффект длительности: "
        f"Friedman p={_f((hyst.get('friedman_hold_effect') or {}).get('p'), 5)}; "
        f"Spearman ρ={_f(hyst['spearman_abs_delta_vs_hold']['rho'])}, "
        f"p={_f(hyst['spearman_abs_delta_vs_hold']['p'], 5)}. "
        "Это тест зависимости от протокола, а не доказательство биологического гистерезиса.",
        "",
        "## 5. Операционные границы устойчивости",
        "",
        "![Рисунок 5](figures/png/fig5_stability_boundaries.png)",
        "",
        "**Рисунок 5. Возникновение режима, бассейн, возврат и достижимость.** "
        "**A** — M на симметричной диагонали. **B** — доля бассейна и статическая граница. "
        "**C** — возврат после ±4 пА только для реализаций с подтверждённым исходным состоянием. "
        "**D** — статическая область и точки, достижимые из покоя.",
        "",
        f"Статическая диагональная граница M≥0,70: "
        f"{_f(stability.get('L2_diagonal_M70_onset_pA'), 1)} пА; "
        f"onset 50%: {_f(stability.get('onset', {}).get('I_onset_frac50'), 1)} пА; "
        f"бассейн 50%: {_f(stability.get('basin_I50_pA'), 1)} пА; "
        f"достижимость из покоя 50%: {_f(stability.get('reachability_from_rest_I50_pA'), 1)} пА.",
        "",
        "## Вывод",
        "",
        "После исправления фазовых ошибок статический M, прямой фазовый критерий и динамические "
        "границы рассчитаны согласованными окнами. Статическая классификация, возникновение режима, "
        "бассейн и достижимость рассматриваются как разные операционные характеристики. "
        "Сильные утверждения о гарантированно безопасных переходах допускаются только при наличии "
        "ненулевой подтверждённой области успеха.",
        "",
        "## Воспроизводимость",
        "",
        "- модели: `models/`;",
        "- обработанные таблицы: `processed/`;",
        "- статистика: `stats/`;",
        "- данные рисунков: `figure_source_data/`;",
        "- скрипты: `scripts/`;",
        "- QC: `qc_report.md` и `qa/`.",
    ]
    path = run_dir / "Отчет_дополнительный_анализ_статья_1_ИСПРАВЛЕННЫЙ.md"
    path.write_text("\n".join(lines), encoding="utf-8")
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
    section.top_margin = section.bottom_margin = Cm(1.7)
    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")

    for line in markdown_path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith("# "):
            p = document.add_heading(text[2:], 0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif text.startswith("## "):
            document.add_heading(text[3:], 1)
        elif text.startswith("!["):
            match = re.match(r"!\[.*?\]\((.*?)\)", text)
            if match:
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(run_dir / match.group(1)), width=Inches(6.55))
        elif text.startswith("- "):
            document.add_paragraph(text[2:].replace("`", ""), style="List Bullet")
        else:
            p = document.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            parts = re.split(r"(\*\*.*?\*\*)", text)
            for part in parts:
                if part.startswith("**") and part.endswith("**"):
                    run = p.add_run(part[2:-2])
                    run.bold = True
                else:
                    p.add_run(part.replace("`", ""))

    output = run_dir / "Отчет_дополнительный_анализ_статья_1_ИСПРАВЛЕННЫЙ.docx"
    document.save(output)
    return output


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    md = build_markdown(run_dir)
    docx = build_docx(run_dir, md)
    return {"markdown": str(md), "docx": str(docx) if docx else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None))
