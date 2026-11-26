"""Create the Article 1 version focused on muscle-output maps and transitions."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches, RGBColor


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Статья1_токи_переходы_веса_PLV_литературные_методы_20261006_v2.docx"
TARGET = ROOT / "Статья1_параметры_мышечного_выхода_20261006.docx"
FIGURE = ROOT / "article1_phase_validation_20261006.png"
ARCHIVE = Path(r"C:\Users\vvguba\Downloads\Telegram Desktop\20261005_222327_b6e22e42d245.zip")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "arialbd.ttf" if bold else "arial.ttf"
    return ImageFont.truetype(str(Path(r"C:\Windows\Fonts") / name), size)


def phase_figure() -> None:
    with zipfile.ZipFile(ARCHIVE) as zf:
        entry = next(n for n in zf.namelist() if n.endswith("raw/map_runs.csv"))
        data = pd.read_csv(zf.open(entry))

    data = data[["plv", "phase_error_deg", "phase_deg", "phase_peaks_deg"]].dropna().copy()
    data["method_difference"] = np.abs(
        (data["phase_deg"] - data["phase_peaks_deg"] + 180.0) % 360.0 - 180.0
    )
    data["bin"] = np.floor(data["phase_error_deg"] / 10.0).astype(int).clip(0, 17)

    width, height = 2400, 1400
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    left, right, top, bottom = 220, 105, 160, 220
    plot_right, plot_bottom = width - right, height - bottom
    plot_width, plot_height = plot_right - left, plot_bottom - top

    def px(x: float) -> float:
        return left + x / 180.0 * plot_width

    def py(y: float) -> float:
        return plot_bottom - y / 180.0 * plot_height

    draw.text((left, 42), "Согласованность двух оценок относительной фазы", font=font(62, True), fill="#111111")
    for value in range(0, 181, 30):
        y = py(value)
        x = px(value)
        draw.line((left, y, plot_right, y), fill="#dddddd", width=2)
        draw.line((x, top, x, plot_bottom), fill="#e6e6e6", width=2)
        label = str(value)
        box = draw.textbbox((0, 0), label, font=font(40))
        draw.text((left - 28 - (box[2] - box[0]), y - 22), label, font=font(40), fill="#222222")
        draw.text((x - (box[2] - box[0]) / 2, plot_bottom + 25), label, font=font(40), fill="#222222")
    draw.rectangle((left, top, plot_right, plot_bottom), outline="#333333", width=3)

    groups = [
        (data[data["plv"] >= 0.70], "PLV ≥ 0,70", "#126b89", -3.0, "circle"),
        (data[data["plv"] < 0.70], "PLV < 0,70", "#c3542f", 3.0, "square"),
    ]
    legend_y = 126
    for subset, label, color, offset, marker in groups:
        aggregate = []
        for index in range(18):
            values = subset.loc[subset["bin"] == index, "method_difference"]
            if len(values) < 30:
                continue
            aggregate.append((index * 10 + 5 + offset, float(values.median()),
                              float(values.quantile(0.1)), float(values.quantile(0.9))))
        centers = [(px(x), py(median)) for x, median, _q10, _q90 in aggregate]
        if len(centers) > 1:
            draw.line(centers, fill=color, width=7, joint="curve")
        for x, median, q10, q90 in aggregate:
            x0, y0 = px(x), py(median)
            draw.line((x0, py(q10), x0, py(q90)), fill=color, width=4)
            draw.line((x0 - 10, py(q10), x0 + 10, py(q10)), fill=color, width=4)
            draw.line((x0 - 10, py(q90), x0 + 10, py(q90)), fill=color, width=4)
            if marker == "circle":
                draw.ellipse((x0 - 9, y0 - 9, x0 + 9, y0 + 9), fill=color)
            else:
                draw.rectangle((x0 - 8, y0 - 8, x0 + 8, y0 + 8), fill=color)
        legend_x = plot_right - 700 if marker == "circle" else plot_right - 345
        draw.line((legend_x, legend_y + 20, legend_x + 60, legend_y + 20), fill=color, width=7)
        draw.text((legend_x + 76, legend_y), label, font=font(40), fill="#222222")

    xlabel = "Ошибка фазы относительно 180° по Гильберту, градусы"
    box = draw.textbbox((0, 0), xlabel, font=font(44))
    draw.text((left + (plot_width - (box[2] - box[0])) / 2, height - 125), xlabel,
              font=font(44), fill="#111111")
    ylabel = "Разница методов, градусы"
    strip = Image.new("RGBA", (800, 75), (255, 255, 255, 0))
    ImageDraw.Draw(strip).text((0, 0), ylabel, font=font(44), fill="#111111")
    rotated = strip.rotate(90, expand=True)
    img.paste(rotated, (25, top + (plot_height - rotated.height) // 2), rotated)
    draw.text((left, height - 49), "Точки — медиана, вертикальные интервалы — 10–90-й процентили; показаны интервалы с n ≥ 30.",
              font=font(32), fill="#444444")
    img.save(FIGURE, dpi=(300, 300))


def replace_citations(value: str) -> str:
    mapping = {11: 9, 12: 10, 13: 11}

    def remap(match: re.Match[str]) -> str:
        numbers = [int(part.strip()) for part in match.group(1).split(",")]
        return "[" + ", ".join(str(mapping.get(number, number)) for number in numbers) + "]"

    return re.sub(r"\[(\d+(?:,\s*\d+)*)\]", remap, value)


def revise() -> None:
    phase_figure()
    doc = Document(SOURCE)
    paras = list(doc.paragraphs)
    assert len(paras) == 83 and len(doc.inline_shapes) == 7

    changes: dict[int, str] = {
        3: (
            "Цель исследования — определить области входных токов, при которых вычислительная полуцентровая модель "
            "формирует регулярное чередование сил сгибателя и разгибателя, и охарактеризовать изменение мышечного "
            "выхода после переключения тока. Анализировали только модельные силы Fflex и Fext. Вместо сводного балла "
            "M отдельно оценивали наличие колебаний, PLV, среднюю относительную фазу и отклонение от противофазы, "
            "частоту, амплитуду, вариабельность циклов и коактивацию. В исправленной численной схеме с шагом 0,025 мс "
            "исследована сетка 21 × 21 токовых пар по 60 независимых реализаций на точку. Операционному критерию "
            "устойчивого противофазного выхода соответствовали 99/441 точек; строгое ядро по нижней границе 95%-го "
            "интервала Уилсона включало 73/441 точки. На диагонали первая точка с долей успешных реализаций не менее "
            "0,5 находилась при токе 6,0 единицы модели; локальная граница зависит от полосы фильтра. Переключения "
            "из внешней в выбранные рабочие точки приводили к установлению режима в 40/40 подтверждённых реализаций. "
            "Предимпульс, медленная рампа и сброс не улучшили длительный успех входа в граничные режимы по сравнению "
            "с прямым скачком. Весовой анализ мышечного выхода остаётся незавершённым, поскольку прежние временные "
            "ряды двух сил не сохранены. Результаты относятся к конкретной нейромеханической модели, а не к "
            "экспериментальной локомоции."
        ),
        8: (
            "Исследование построено в четыре последовательных шага: (1) карта режимов по токам; (2) динамика "
            "мышечного выхода после переключения тока; (3) сравнение процедур входа в граничный режим; "
            "(4) аналогичная карта и переходы при изменении синаптических весов. Последний шаг пока описан как "
            "протокол для будущих расчётов, а не как полученный результат."
        ),
        19: "Протокол анализа",
        21: (
            "Этап 2. В 60-секундных реализациях ток переключался в 20 с между внешней точкой (4,4), внутренней "
            "(17,15), граничной (14,15) и высокотоковой опорной точкой (20,20); 40 парных реализаций на переход. "
            "Для динамики использованы окна по 2 с с шагом 0,25 с. Регистрировались вход в режим, устойчивое "
            "установление или потеря режима (не менее 3 с), провалы и рецидивы. Из-за длины окна и правила "
            "подтверждения самый ранний регистрируемый момент устойчивого входа ограничен примерно 3,4 с после "
            "переключения и не является физиологической латентностью."
        ),
        23: (
            "Этап 3. Три процедуры входа в выбранные граничные цели — предимпульс, медленная рампа и сброс — "
            "сравнивались с прямым скачком в 60 парных реализациях на цель. Первичный исход — устойчивое сохранение "
            "режима после достижения конечного тока без рецидива до конца записи."
        ),
        24: (
            "Этап 4. Для синаптических весов подготовлен протокол: варьировать масштаб взаимного торможения "
            "полуцентров при неизменном отношении двух базовых связей 0,8:0,6, строить статические карты тех же "
            "мышечных характеристик и выполнять парные переключения веса. Для сопоставимости необходимы схема fixed, "
            "заранее указанные токовые точки, одинаковые правила оценки и сохранение временных рядов t, Fflex и Fext "
            "для каждой реализации. Старый опыт с весами проводился при другом шаге и сохранял лишь M, частоту и "
            "интегральные характеристики; его нельзя переобозначить как опыт по мышечному PLV."
        ),
        27: "Пространство токов и область противофазного выхода",
        41: "Переключения тока и динамика мышечного выхода",
        48: "Проверка фазовой оценки",
        49: paras[49].text.replace(
            "не исключает пропущенных или дополнительных пиков отдельных циклов.",
            "не исключает пропущенных или дополнительных пиков отдельных циклов (рис. 6)."
        ),
        53: "Сравнение способов входа в граничный режим",
        54: (
            "Для трёх граничных целей доля непрерывного успеха после достижения конечного тока составляла лишь "
            "примерно 0–10% у прямого скачка и сравниваемых процедур. Ни одно из девяти парных сравнений "
            "предимпульса, рампы или сброса с прямым скачком не показало преимущества после поправки Холма. Эти "
            "результаты ограничивают вывод тремя испытанными протоколами и выбранными граничными точками."
        ),
        55: "Синаптические веса и границы имеющихся данных",
        56: (
            "В предыдущем опыте масштаб взаимного торможения полуцентров менялся на фоне фиксированного тока 14. "
            "Однако старые таблицы содержат только составной балл M, частоту и некоторые интегральные характеристики. "
            "В них нет парных временных рядов Fflex(t), Fext(t), необходимых для проверки активности обеих мышц, "
            "PLV, фазы и коактивации; численная схема и шаг также отличаются от токового исследования. Поэтому по "
            "имеющимся данным нельзя определить, как изменение этих двух связей влияет на противофазный мышечный "
            "выход. Для завершения анализа необходимо повторить весовую карту и парные переключения по описанному "
            "выше протоколу с сохранением обеих сил."
        ),
        66: (
            "В модели найдена область токов с регулярным противофазным выходом сил сгибателя и разгибателя. "
            "Её характеризуют активность обеих мышц, PLV вместе со средней фазой, частота и регулярность циклов; "
            "единого M или одного PLV недостаточно. Переключения тока воспроизводимо меняют режим, но "
            "предимпульс, рампа и сброс не улучшили устойчивый вход в граничных точках. Влияние синаптических "
            "весов требует отдельных расчётов по обеим силам."
        ),
    }

    for index, value in changes.items():
        paras[index].text = value
    paras[66].paragraph_format.keep_together = True

    remove_indices = {22, 45, 46, 47, 50, 51, 52, 62, 63, 77, 78, 82}
    for index in remove_indices:
        node = paras[index]._element
        node.getparent().remove(node)

    for index, new_number in ((79, 9), (80, 10), (81, 11)):
        paras[index].text = re.sub(r"^\d+\.", f"{new_number}.", paras[index].text)

    for paragraph in doc.paragraphs:
        updated = replace_citations(paragraph.text)
        if updated != paragraph.text:
            paragraph.text = updated

    image_paragraph = doc.add_paragraph()
    image_paragraph.alignment = 1
    image_paragraph.paragraph_format.keep_with_next = True
    image_paragraph.add_run().add_picture(str(FIGURE), width=Inches(6.4))
    caption = doc.add_paragraph(
        "Рис. 6. Разница между относительной фазой мышечных сил по преобразованию Гильберта и по пикам "
        "в зависимости от ошибки относительно противофазы. Точки показывают медиану, интервалы — 10-й и 90-й "
        "процентили в 10-градусных интервалах; интервалы с n < 30 не показаны. Отдельно представлены реализации "
        "с PLV ≥ 0,70 и PLV < 0,70."
    )
    caption.paragraph_format.keep_together = True
    paras[49]._element.addnext(image_paragraph._element)
    image_paragraph._element.addnext(caption._element)

    # Remove package relationships for the two deleted figures as well as their media parts.
    used_images = {
        element.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
        for element in doc.part.element.xpath(".//a:blip")
    }
    for rel_id, rel in list(doc.part.rels.items()):
        if rel.reltype.endswith("/image") and rel_id not in used_images:
            doc.part.drop_rel(rel_id)

    # The source template applies a blue border to Title and blue heading text.
    # Use the requested restrained black title/heading hierarchy in the clean copy.
    for name in ("Title", "Heading 1", "Heading 2"):
        style = doc.styles[name]
        style.font.color.rgb = RGBColor(0, 0, 0)
        color = style._element.rPr.find(qn("w:color"))
        if color is not None:
            for attribute in ("themeColor", "themeShade", "themeTint"):
                color.attrib.pop(qn(f"w:{attribute}"), None)
    title_properties = doc.styles["Title"]._element.pPr
    border = title_properties.find(qn("w:pBdr"))
    if border is not None:
        title_properties.remove(border)

    # The source had a manual break before references; removing it avoids an
    # otherwise nearly empty page after the shortened conclusion.
    for paragraph in list(doc.paragraphs):
        if paragraph.text.strip():
            continue
        if any(br.get(qn("w:type")) == "page" for br in paragraph._element.xpath(".//w:br")):
            paragraph._element.getparent().remove(paragraph._element)

    assert len(doc.inline_shapes) == 6
    text = "\n".join(paragraph.text.lower() for paragraph in doc.paragraphs)
    for forbidden in ("гистерез", "бистабил", "аттрактор", "петл"):
        assert forbidden not in text, forbidden
    doc.save(TARGET)
    print(TARGET)
    print(FIGURE)
    print(f"paragraphs={len(doc.paragraphs)} figures={len(doc.inline_shapes)}")


if __name__ == "__main__":
    revise()
