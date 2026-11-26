"""Build a cautious current-extension revision of Article 1 from confirmed runs."""

from __future__ import annotations

import csv
import io
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
QA = Path(__file__).resolve().parent
SOURCE = ROOT / "Статья1_параметры_мышечного_выхода_20261006.docx"
OUTPUT = ROOT / "Статья1_параметры_мышечного_выхода_полные_карты_20261006.docx"
ARCHIVE = Path(r"C:\Users\vvguba\Downloads\Telegram Desktop\20261006_191957_b6e22e42d245.zip")

FONT_PATH = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD_PATH = Path(r"C:\Windows\Fonts\arialbd.ttf")
INK = "#1d2833"
MUTED = "#667789"
GRID = "#dce3e9"
TEAL = "#087f8c"
ORANGE = "#db7f1d"
BLUE = "#2c5d9a"


def font(size: int, bold: bool = False):
    return ImageFont.truetype(str(FONT_BOLD_PATH if bold else FONT_PATH), size)


def read_confirm_runs():
    with zipfile.ZipFile(ARCHIVE) as archive:
        name = next(n for n in archive.namelist() if n.endswith("/raw/confirm60_runs.csv"))
        return list(csv.DictReader(io.TextIOWrapper(archive.open(name), encoding="utf-8-sig")))


def working(row, column):
    return row[column] == "1"


def wilson(k: int, n: int, z: float = 1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def summarize(runs):
    by_point = defaultdict(list)
    for row in runs:
        by_point[(float(row["J"]), float(row["dI"]))].append(row)
    assert len(runs) == 26580 and len(by_point) == 443
    assert all(len(v) == 60 for v in by_point.values())
    summary = {}
    for key, vals in by_point.items():
        k_h = sum(working(r, "muscle_working") for r in vals)
        k_joint = sum(working(r, "muscle_working") and working(r, "muscle_working_peaks") for r in vals)
        summary[key] = {"k_h": k_h, "k_joint": k_joint, "rows": vals}
    assert sum(v["k_h"] >= 48 for v in summary.values()) == 151
    assert sum(v["k_joint"] >= 48 for v in summary.values()) == 142
    assert sum(wilson(v["k_joint"], 60)[0] >= 0.8 for v in summary.values()) == 90
    return summary


def draw_centered(draw, xy, content, face, fill=INK):
    box = draw.textbbox((0, 0), content, font=face)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1]), content, font=face, fill=fill)


def make_map(summary):
    image = Image.new("RGB", (2400, 1550), "white")
    d = ImageDraw.Draw(image)
    left, top, right, bottom = 220, 95, 2130, 1240
    xp = lambda j: left + (j / 52.0) * (right - left)
    yp = lambda delta: bottom - ((delta + 60.0) / 120.0) * (bottom - top)
    for j in range(0, 51, 10):
        x = xp(j)
        d.line((x, top, x, bottom), fill=GRID, width=3)
        draw_centered(d, (x, bottom + 21), str(j), font(35), MUTED)
    for delta in range(-60, 61, 20):
        y = yp(delta)
        d.line((left, y, right, y), fill=GRID if delta else "#a8b5c0", width=3)
        text = f"{delta:+d}" if delta else "0"
        box = d.textbbox((0, 0), text, font=font(35))
        d.text((left - 25 - (box[2] - box[0]), y - 21), text, font=font(35), fill=MUTED)
    d.line((left, top, left, bottom, right, bottom), fill=INK, width=5)

    # Plot low-probability points first so the operational region remains visible.
    def color(p):
        if p < 0.2:
            return "#cbd3db"
        if p < 0.5:
            return "#91b4cc"
        if p < 0.8:
            return "#e9b66b"
        return TEAL

    values = sorted(summary.items(), key=lambda item: item[1]["k_joint"])
    for (j, delta), item in values:
        p = item["k_joint"] / 60
        x, y = xp(j), yp(delta)
        r = 8 if p >= 0.8 else 6
        d.ellipse((x - r, y - r, x + r, y + r), fill=color(p), outline="white" if p >= 0.8 else None, width=2)

    draw_centered(d, ((left + right) / 2, 1305), "J = (Iсг + Iразг)/2, ед. модели", font(43))
    d.text((left, 16), "ΔI = Iсг − Iразг, ед. модели", font=font(42), fill=INK)
    d.text((left + 650, 16), "443 проверенные точки · 60 реализаций/точку", font=font(35), fill=MUTED)
    legend = [
        ("#cbd3db", "< 0,20"),
        ("#91b4cc", "0,20–0,49"),
        ("#e9b66b", "0,50–0,79"),
        (TEAL, "≥ 0,80"),
    ]
    lx = 1080
    d.text((lx, 1390), "Доля: Гильберт ∩ пики", font=font(32, True), fill=INK)
    for i, (fill, label) in enumerate(legend):
        x = lx + 340 * i
        y = 1450
        d.ellipse((x, y, x + 20, y + 20), fill=fill)
        d.text((x + 28, y - 4), label, font=font(29), fill=INK)
    path = QA / "fig_new_05_confirmed_joint_map.png"
    image.save(path, dpi=(300, 300), optimize=True)
    return path


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    aa = tuple(int(a[i : i + 2], 16) for i in (1, 3, 5))
    bb = tuple(int(b[i : i + 2], 16) for i in (1, 3, 5))
    return tuple(round(x + (y - x) * t) for x, y in zip(aa, bb))


def make_direct_current_maps(summary):
    """Four strictly pointwise maps in the original two-current coordinates."""
    width, height = 2800, 2310
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)

    def panel(x0, y0, letter, title, metric, lo, hi, low_color, high_color):
        left, top = x0 + 165, y0 + 125
        right, bottom = left + 875, top + 875
        x_at = lambda val: left + val / 62 * (right - left)
        y_at = lambda val: bottom - val / 62 * (bottom - top)
        draw.text((x0 + 24, y0 + 22), letter, font=font(55, True), fill=INK)
        draw.text((x0 + 108, y0 + 37), title, font=font(39, True), fill=INK)
        for tick in (0, 20, 40, 60):
            x, y = x_at(tick), y_at(tick)
            draw.line((x, top, x, bottom), fill=GRID, width=2)
            draw.line((left, y, right, y), fill=GRID, width=2)
            draw_centered(draw, (x, bottom + 19), str(tick), font(29), MUTED)
            label = str(tick)
            box = draw.textbbox((0, 0), label, font=font(29))
            draw.text((left - 22 - box[2], y - 16), label, font=font(29), fill=MUTED)
        draw.line((left, top, left, bottom, right, bottom), fill=INK, width=4)

        plot_rows = []
        missing_rows = []
        for (j, delta), item in summary.items():
            i_flex = j + delta / 2
            i_ext = j - delta / 2
            value = metric(item)
            if 0 <= i_flex <= 62 and 0 <= i_ext <= 62:
                if value is None:
                    missing_rows.append((i_flex, i_ext))
                else:
                    plot_rows.append((value, i_flex, i_ext))
        for i_flex, i_ext in missing_rows:
            x, y = x_at(i_flex), y_at(i_ext)
            draw.line((x - 4, y - 4, x + 4, y + 4), fill="#a9b1b9", width=2)
            draw.line((x - 4, y + 4, x + 4, y - 4), fill="#a9b1b9", width=2)
        # Darker, high-valued markers are drawn last so closely sampled lines are legible.
        for value, i_flex, i_ext in sorted(plot_rows):
            fill = blend(low_color, high_color, (value - lo) / (hi - lo))
            x, y = x_at(i_flex), y_at(i_ext)
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=fill)

        draw_centered(draw, ((left + right) / 2, bottom + 74), "Iсг, ед. модели", font(31), INK)
        ylabel = Image.new("RGBA", (270, 60), (255, 255, 255, 0))
        yd = ImageDraw.Draw(ylabel)
        yd.text((0, 3), "Iразг, ед. модели", font=font(31), fill=INK)
        ylabel = ylabel.rotate(90, expand=True)
        image.paste(ylabel, (x0 + 24, top + 305), ylabel)

        bx0, bx1 = x0 + 1100, x0 + 1135
        by0, by1 = top + 45, bottom - 45
        for yy in range(by0, by1):
            frac = 1 - (yy - by0) / max(1, by1 - by0)
            draw.line((bx0, yy, bx1, yy), fill=blend(low_color, high_color, frac), width=1)
        draw.rectangle((bx0, by0, bx1, by1), outline=INK, width=2)
        for val in (lo, (lo + hi) / 2, hi):
            y = by1 - (val - lo) / (hi - lo) * (by1 - by0)
            label = f"{val:.2f}".rstrip("0").rstrip(".").replace(".", ",")
            draw.text((bx1 + 12, y - 15), label, font=font(28), fill=INK)

    def median_or_none(item, field, predicate):
        values = valid_numbers(item["rows"], field, predicate)
        return statistics.median(values) if values else None

    panel(25, 20, "a", "Рабочее чередование", lambda item: item["k_joint"] / 60,
          0, 1, "#e7edf1", "#006f7d")
    panel(1410, 20, "b", "Медианный PLV", lambda item: median_or_none(
          item, "plv", lambda row: working(row, "phase_valid")), 0, 1, "#e8edf3", "#2460a0")
    panel(25, 1165, "c", "Медианная коактивация", lambda item: median_or_none(
          item, "coactivation", lambda row: working(row, "active_both")), 0, 0.4, "#fff0d4", "#b64d1b")
    panel(1410, 1165, "d", "Расхождение фазовых меток", lambda item: (
          item["k_h"] - item["k_joint"]) / 60, 0, 1, "#f6e9ed", "#b41446")
    path = QA / "fig_new_05_full_current_maps.png"
    image.save(path, dpi=(300, 300), optimize=True)
    return path


def valid_numbers(rows, key, condition):
    values = []
    for row in rows:
        if condition(row):
            try:
                x = float(row[key])
            except (ValueError, TypeError):
                continue
            if math.isfinite(x):
                values.append(x)
    return values


def panel(draw, rect, tag, title, y_label, y_range, x_values, series, guides=()):
    x0, y0, x1, y1 = rect
    px0, py0, px1, py1 = x0 + 105, y0 + 85, x1 - 38, y1 - 90
    xmap = lambda value: px0 + ((value - 5) / 47) * (px1 - px0)
    ymap = lambda value: py1 - ((value - y_range[0]) / (y_range[1] - y_range[0])) * (py1 - py0)
    draw.text((x0 + 16, y0 + 7), tag, font=font(52, True), fill=INK)
    draw.text((x0 + 85, y0 + 18), title, font=font(38, True), fill=INK)
    for t in [0, 0.25, 0.5, 0.75, 1]:
        yval = y_range[0] + t * (y_range[1] - y_range[0])
        y = ymap(yval)
        draw.line((px0, y, px1, y), fill=GRID, width=2)
        label = f"{yval:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        box = draw.textbbox((0, 0), label, font=font(27))
        draw.text((px0 - 17 - box[2], y - 16), label, font=font(27), fill=MUTED)
    for tick in [10, 20, 30, 40, 50]:
        x = xmap(tick)
        draw.line((x, py0, x, py1), fill="#edf1f4", width=2)
        draw_centered(draw, (x, py1 + 14), str(tick), font(28), MUTED)
    draw.line((px0, py0, px0, py1, px1, py1), fill=INK, width=4)
    for val, label in guides:
        y = ymap(val)
        for x in range(int(px0), int(px1), 20):
            draw.line((x, y, min(x + 10, px1), y), fill="#a77a4d", width=3)
        draw.text((px1 - 125, y - 35), label, font=font(25), fill="#8d663e")
    for values, color, shape in series:
        coords = [(xmap(x), ymap(y)) for x, y in zip(x_values, values)]
        for a, b in zip(coords, coords[1:]):
            draw.line((*a, *b), fill=color, width=5)
        for x, y in coords:
            if shape == "square":
                draw.rectangle((x - 8, y - 8, x + 8, y + 8), fill=color, outline="white", width=2)
            else:
                draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline="white", width=2)
    draw.text((px0, py1 + 51), "J, ед. модели", font=font(28), fill=INK)


def make_diagonal(summary):
    diag = [(j, item) for (j, delta), item in summary.items() if delta == 0 and j <= 50]
    diag.sort()
    js = [j for j, _ in diag]
    assert [int(j) for j in js] == [6, 7, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 50]
    pj = [item["k_joint"] / 60 for _, item in diag]
    plv = [statistics.median(valid_numbers(item["rows"], "plv", lambda r: working(r, "phase_valid"))) for _, item in diag]
    coact = [statistics.median(valid_numbers(item["rows"], "coactivation", lambda r: working(r, "active_both"))) for _, item in diag]
    cv = [statistics.median(valid_numbers(item["rows"], "cv", lambda r: working(r, "active_both"))) for _, item in diag]

    image = Image.new("RGB", (2400, 1720), "white")
    d = ImageDraw.Draw(image)
    panel(d, (50, 35, 1175, 850), "a", "Доля рабочего выхода", "доля", (0, 1), js,
          [(pj, TEAL, "square")], guides=[(0.8, "0,80")])
    panel(d, (1230, 35, 2350, 850), "b", "Медианный PLV", "PLV", (0, 1), js,
          [(plv, TEAL, "circle")], guides=[(0.7, "0,70")])
    panel(d, (50, 870, 1175, 1680), "c", "Медианная коактивация", "коактивация", (0, 0.4), js,
          [(coact, ORANGE, "circle")], guides=[(0.25, "0,25")])
    panel(d, (1230, 870, 2350, 1680), "d", "Медианный CV периода", "CV", (0, 0.4), js,
          [(cv, BLUE, "circle")])
    path = QA / "fig_new_06_diagonal_muscle_metrics.png"
    image.save(path, dpi=(300, 300), optimize=True)
    return path


def set_para(paragraph, value):
    paragraph.text = value


def insert_before(anchor, value="", style=None):
    p = anchor.insert_paragraph_before(value)
    if style:
        p.style = style
    return p


def add_figure_before(anchor, picture, caption):
    p = insert_before(anchor)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(picture), width=Inches(6.46))
    c = insert_before(anchor, caption)
    c.paragraph_format.space_after = Pt(9)


def update_document(direct_map_path, map_path, diagonal_path):
    doc = Document(SOURCE)
    ps = doc.paragraphs
    assert len(doc.inline_shapes) == 6
    assert ps[40].text.startswith("Переключения тока")

    set_para(ps[1], "Рабочая редакция статьи 1 · расширенная токовая карта · 6 октября 2026 г.")
    set_para(ps[3],
        "Цель исследования — определить области входных токов, при которых вычислительная полуцентровая модель формирует регулярное чередование сил сгибателя и разгибателя, и охарактеризовать изменение мышечного выхода после переключения тока. Анализировали только модельные силы Fflex и Fext. Вместо сводного балла M раздельно оценивали активность, PLV, относительную фазу, частоту, регулярность циклов и коактивацию. На исходной сетке 0–20 единиц модели по каждому току операционному критерию соответствовали 99/441 точек (60 независимых реализаций на точку). После снятия программного ограничения тока исследовали дополнительно 443 подтверждённые пары по 60 реализаций: 151/443 точки прошли основной критерий, 142/443 — также проверку фазового сдвига по пикам. На диагонали равных токов доля рабочих реализаций составила 58/60 при J=7, 54/60 при J=36 и 4/60 при J=40; при высоком токе обе силы оставались активными, но снижался PLV и возрастала коактивация. Допустимый дисбаланс токов сначала увеличивался, затем уменьшался; удалённые участки карты оказались зависимы от способа оценки фазы. Переключения в выбранные рабочие точки приводили к установлению режима, однако предимпульс, рампа и сброс не улучшили длительный успех входа в граничные режимы. Проверка шага интегрирования в верхней части расширенной карты не полностью пройдена, поэтому точная верхняя граница остаётся предварительной."
    )
    set_para(ps[12],
        "Первоначальная дискретизация задавала конечную амплитуду импульса спайка на один шаг Эйлера, из-за чего его интеграл уменьшался вместе с шагом и при 0,05 мс исчезал мышечный выход. В рабочей схеме фиксированы интеграл спайкового импульса относительно опорного шага 0,1 мс и интенсивность шума. Это модификация исходной дискретной модели, а не доказательство сходимости её прежнего кода. Независимая реализация схемы legacy совпала с исходной по силе в 36/36 проверках. Для исходной карты 0–20 шаг 0,025 мс прошёл заранее заданные сравнения с 0,0125 мс по частоте, PLV, фазовой ошибке, амплитуде, коактивации и доле успешных реализаций. На расширенной карте при одной проверенной высокотоковой паре различие частоты и PLV превысило заданный допуск; поэтому результаты верхнего края считаются предварительными."
    )
    insert_before(ps[21],
        "Этап 1а. Перед расширением карты снято ограничение драйвера, которое обрезало запрошенные токи выше 20 единиц; изменено только разрешённое значение входа (0–80), ядро модели и правила анализа сохранены. На пересекающихся старых точках получено воспроизведение 60/60 контрольных прогонов. Расширенная карта содержит 443 подтверждённые токовые пары (26 580 независимых 10-секундных прогонов, анализ последних 5 с; масштаб связей s=1). Для описания геометрии использовали J=(Iсг+Iразг)/2 и ΔI=Iсг−Iразг. Помимо основной метки, для каждой реализации проверяли совпадение допустимого фазового угла по преобразованию Гильберта и по пикам сил; это проверка определения фазового сдвига, а не независимое измерение PLV. Непроверенные промежутки между точками не интерполировали."
    )

    # Old images retain their positions; only the numbering following the new results changes.
    set_para(ps[41], ps[41].text.replace("рис. 5", "рис. 8"))
    set_para(ps[43], ps[43].text.replace("Рис. 5.", "Рис. 8."))
    set_para(ps[45], ps[45].text.replace("рис. 6", "рис. 9"))
    set_para(ps[47], ps[47].text.replace("Рис. 6.", "Рис. 9."))

    new_anchor = ps[40]
    insert_before(new_anchor, "Расширение токовой карты", "Heading 2")
    insert_before(new_anchor,
        "Исправление ограничения драйвера показало, что край первоначального квадрата 0–20 не является верхней границей ритмического мышечного выхода. В расширенной серии получено 443 подтверждённые точки по 60 реализаций без численных отказов. Основная метка выделяет 151/443 номинальных и 92/443 строгих точек; при дополнительном требовании допустимого угла фазы по пикам остаются 142/443 и 90/443. Эти числа характеризуют специально выбранные подтверждённые точки, а не долю площади всего пространства токов. Карты по двум входным токам представлены на рис. 5; тот же набор точек в координатах среднего тока и дисбаланса показан на рис. 6. Белые промежутки между точками не интерполировались."
    )
    add_figure_before(new_anchor, direct_map_path,
        "Рис. 5. Расширенные карты по двум входным токам сгибателя Iсг и разгибателя Iразг. Показаны 443 адаптивно выбранные подтверждённые пары по 60 реализаций: а — доля реализаций, удовлетворивших основной метке и допуску фазового угла по пикам; б — медианный PLV среди реализаций с определённой фазой; в — медианная коактивация при активности обеих сил; г — доля реализаций, прошедших основную метку, но не подтвердивших допустимый угол по пикам. Цветовые шкалы различаются; PLV и коактивация сами по себе не означают успешное чередование. Серый крест означает неопределённый показатель, белый промежуток — непроверенный ток. Токи указаны в единицах модели."
    )
    add_figure_before(new_anchor, map_path,
        "Рис. 6. Те же подтверждённые токовые пары в координатах среднего тока J и дисбаланса ΔI. Цвет показывает долю из 60 реализаций, одновременно удовлетворивших основной метке и проверке допустимого фазового угла по пикам сил. Каждая точка обозначает измеренную пару; белые промежутки не следует трактовать как нерабочую область или непрерывно интерполировать. Токи указаны в единицах модели."
    )
    insert_before(new_anchor,
        "На диагонали ΔI=0 рабочий выход по основной метке наблюдался в 45/60 реализаций при J=6, в 58/60 при J=7, в 60/60 при J=8 и в 54/60 при J=36. Локальный спад при J=12 (39/60) исключает монотонное описание области. При J=40 рабочими оставались лишь 4/60 реализаций, а при J=50 — 0/60, хотя обе силы были активны во всех 60 реализациях в каждой из этих точек. Между J=36 и J=40 на проверенной диагонали наблюдается переход к нестабильному чередованию, но точная граница и поведение между измеренными токами не определены. Медианный PLV изменился с 0,974 при J=36 до 0,464 при J=40; медианная коактивация выросла с 0,182 до 0,251 (рис. 7). Таким образом, верхнее ограничение связано не с исчезновением мышечных сил, а с нарушением регулярного чередования по принятым критериям."
    )
    add_figure_before(new_anchor, diagonal_path,
        "Рис. 7. Диагональное сечение расширенной карты (Iсг=Iразг=J, по 60 реализаций на точку): а — доля рабочего выхода при согласии основной метки с фазовым углом по пикам; б — медианный PLV допустимых сил; в — медианная коактивация активных сил; г — медианный коэффициент вариации периода. Пунктирные линии показывают операционные пороги, а не физиологические нормы. Соединяющие линии служат ориентиром для чтения проверенных точек и не являются интерполяцией режима."
    )
    insert_before(new_anchor,
        "В центральной части карты набор проверенных точек, удовлетворяющих обоим определениям фазового угла, расширяется от ΔI=−0,5…+0,5 при J=8 до ΔI=−17…+16 при J=24 и затем сужается до ΔI=−7,5…+4,5 при J=36. Эти крайние значения задают охват успешных проверенных точек, но не доказывают сплошность всех промежуточных токов. В удалённых точках J=24, ΔI=−35 и +34,5 основная метка давала по 53/60 успехов, тогда как критерий фазового угла по пикам — 0/60. Поэтому отдельные удалённые «острова» пока не подтверждены как функциональные режимы."
    )

    insert_before(ps[46],
        "Для исходной карты 0–20 согласие фазовых оценок было высоким, но его нельзя автоматически переносить на сильный дисбаланс расширенной карты. В последней 142/443 точки сохраняют номинальный статус после проверки угла по пикам против 151/443 по основной метке; особенно выражено расхождение в двух удалённых точках при J=24 и |ΔI|≈35. При J=24, ΔI=−35 медианная ошибка относительно противофазы составляет 22,1° по Гильберту и 69,2° по пикам; в зеркальной удалённой точке — 23,1° и 70,4°. Причина расхождения требует изучения формы самих сил и событийной структуры циклов."
    )
    set_para(ps[53],
        "Исходная карта и её корректное расширение подтверждают существование протяжённой, но не монотонно расширяющейся области регулярного противофазного мышечного выхода в данной модели. Это согласуется с представлением о диапазонах работоспособности генераторов, зависящих от управляющего привода [1–3], а не с поиском единственного «наилучшего» значения. По [5] сходный функциональный выход может возникать при разных сочетаниях параметров, что делает будущую карту ток×вес важной. Наблюдаемое сужение области и падение PLV у верхнего края относятся именно к модельным силам, а не к нейронной синхронизации, ЭМГ или движению животного."
    )
    insert_before(ps[57],
        "Новая карта показывает, почему одного PLV недостаточно и на расширенном диапазоне. При J=40 обе силы остаются активными, а средний фазовый угол может находиться близко к 180°, однако низкая концентрация разности фаз и увеличенная коактивация не позволяют считать выход устойчивым чередованием. С другой стороны, в удалённых точках при большом |ΔI| высокий PLV и приемлемая фаза Гильберта не согласуются с фазой по пикам. Следовательно, центральная часть области поддержана двумя операционными определениями угла, а удалённые участки требуют разбора формы мышечных циклов без преждевременного объявления отдельных режимов."
    )
    set_para(ps[57],
        "Главные ограничения расширенной токовой карты связаны с анализом модельных мышечных сил. Во-первых, границы выделены на конечном и неравномерно подтверждённом наборе токовых точек; промежутки между ними, в том числе у верхнего края, не исследованы с тем же числом реализаций. Во-вторых, критерий рабочего выхода чувствителен к выбору полосы, окна и допуска фазового угла; при сильном дисбалансе оценки фазы по Гильберту и по пикам расходятся. В-третьих, высокотоковая контрольная пара не прошла заданный тест изменения шага интегрирования: при переходе от 0,025 к 0,0125 мс различие медианной частоты составило 0,198 Гц, PLV — 0,065. Дополнительные 60 реализаций дали близкую бинарную долю (48/60 и 49/60), но не устраняют расхождения непрерывных характеристик. Поэтому численную устойчивость верхней границы необходимо подтвердить до журнальной подачи. Физические единицы входного тока и подписи старых рисунков также требуют согласования; весовой этап остаётся отдельной задачей."
    )
    set_para(ps[59],
        "В вычислительной модели найдена протяжённая область токов с регулярным противофазным выходом сил сгибателя и разгибателя. Исходное ограничение карты токами 0–20 было ограничением протокола, а не доказанной верхней границей режима. На расширенной диагонали при J=36 рабочий выход сохранялся в 54/60 реализаций, при J=40 — лишь в 4/60; исчезает прежде всего устойчивое чередование, а не активность мышц. Центральная область допустимого дисбаланса сначала расширяется, затем сужается, но её промежутки и удалённые участки требуют дополнительных проверок. Для интерпретации нужны совместно активность, PLV, средняя фаза, регулярность циклов и коактивация; отдельные высокотоковые и сильнодисбалансные результаты пока ограничены численной чувствительностью и расхождением оценок фазы. Переключения тока воспроизводимо меняют мышечный выход, тогда как три испытанные процедуры не улучшили длительный вход в граничные режимы."
    )

    doc.save(OUTPUT)
    check = Document(OUTPUT)
    assert len(check.inline_shapes) == 9
    assert any("Расширение токовой карты" == p.text for p in check.paragraphs)
    return OUTPUT


if __name__ == "__main__":
    runs = read_confirm_runs()
    summary = summarize(runs)
    direct_map_path = make_direct_current_maps(summary)
    map_path = make_map(summary)
    diagonal_path = make_diagonal(summary)
    output = update_document(direct_map_path, map_path, diagonal_path)
    print(output)
    print(direct_map_path)
    print(map_path)
    print(diagonal_path)
