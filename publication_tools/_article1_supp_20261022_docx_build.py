"""Append verified supplementary figures S4–S7 to the Article 1 manuscript."""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Статья1_равномерная_карта_токов_итог_20261021.docx"
OUTPUT = ROOT / "Статья1_с_дополнительными_рисунками_20261022.docx"
ORIGINALS = (
    ROOT
    / "_article1_supp_20261022_source"
    / "20261016_154317_b6e22e42d245"
    / "09_figures_supplement"
    / "png"
)
REPLOTS = ROOT / "_article1_supp_20261022_figures"


def figure_path(name: str) -> Path:
    candidate = REPLOTS / name.replace(".png", "_english_tnr.png")
    return candidate if candidate.exists() else ORIGINALS / name


doc = Document(SOURCE)
assert not any(p.text.startswith("Рис. S4.") for p in doc.paragraphs)

# The source document has S3 after w:sectPr. Restore the standard OOXML order
# so subsequent figures render after S3, not immediately before it.
body = doc._element.body
section_properties = body.sectPr
if section_properties is not None and body[-1] is not section_properties:
    body.remove(section_properties)
    body.append(section_properties)

# Explain in the methods that the added diagnostics use separate, older samples.
results_heading = next(
    p for p in doc.paragraphs if p.style.name == "Heading 1" and p.text == "Результаты"
)
method_note = results_heading.insert_paragraph_before(
    "Дополнительные проверки алгоритма классификации и отдельных расчётных условий "
    "показаны на рис. S4–S7. Они включают прежние выбранные проверки шага "
    "интегрирования, синтетические тесты, анализ порогов на адаптивной выборке "
    "и отдельный контроль абсолютного шума; статистику новой равномерной карты "
    "по ним не пересчитывали.",
    style="Normal",
)
method_note.paragraph_format.space_after = Pt(6)


def append_figure(name: str, width_cm: float, caption: str, page_break: bool = False) -> None:
    image_file = figure_path(name)
    assert image_file.is_file(), image_file
    if page_break:
        break_para = doc.add_paragraph()
        break_para.add_run().add_break(WD_BREAK.PAGE)
    image_para = doc.add_paragraph()
    image_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    image_para.paragraph_format.space_after = Pt(5)
    image_para.paragraph_format.keep_with_next = True
    image_para.add_run().add_picture(str(image_file), width=Cm(width_cm))
    cap_para = doc.add_paragraph(caption, style="Normal")
    cap_para.paragraph_format.keep_together = True
    cap_para.paragraph_format.space_after = Pt(13)


append_figure(
    "figS01_dt.png",
    15.2,
    "Рис. S4. Выборочные проверки зависимости результатов от шага интегрирования "
    "в прежней серии (условия D01–D32). Кружки показывают результат для непрерывных "
    "показателей, квадраты — для долей операционных классов; таблица на рисунке "
    "расшифровывает пары токов, шум и сравниваемые шаги. Эти 32 условия не являются "
    "полной проверкой шага для новой равномерной сетки 0–200.",
    page_break=True,
)

append_figure(
    "figS02_synth.png",
    15.5,
    "Рис. S5. Пятнадцать синтетических контрольных примеров для проверки правил "
    "классификации мышечного выхода. Значение 1 означает успешное прохождение теста. "
    "Это искусственные входы анализатора, а не новые реализации модели CPG и не "
    "оценки распространённости режимов.",
)

append_figure(
    "figS03_sens.png",
    15.5,
    "Рис. S6. Чувствительность распределения операционных классов к сочетанию "
    "порогов перекрытия C и ошибки положения пиков. Диагностика выполнена на прежней "
    "адаптивной серии: 7520 траекторий в 232 измеренных парах токов. Горизонтальная "
    "ось перечисляет варианты правила классификации, а не значения тока. Итоговые "
    "рабочие узлы новой карты определены одним заранее зафиксированным правилом.",
)

append_figure(
    "figS_noise_controls.png",
    15.5,
    "Рис. S7. Контроль нулевого и малого фиксированного шума для трёх "
    "высокотоковых пар, по 40 реализаций на условие. Точки и интервалы описывают "
    "перекрытие мышечных сил C. Эти условия не объединялись с факторной схемой 2×2 "
    "и не эквивалентны основному протоколу относительного шума, величина которого "
    "зависит от тока.",
)

doc.save(OUTPUT)
check = Document(OUTPUT)
assert len(check.inline_shapes) == 15, len(check.inline_shapes)
assert len(check._element.xpath(".//m:oMath")) == 3
assert all(any(p.text.startswith(f"Рис. S{i}.") for p in check.paragraphs) for i in range(1, 8))
assert [int(p.text.split(".")[1].strip().split("S")[1]) for p in check.paragraphs if p.text.startswith("Рис. S")] == list(range(1, 8))
print(OUTPUT)
print("figures:", len(check.inline_shapes), "native equations:", len(check._element.xpath(".//m:oMath")))
