from __future__ import annotations

from pathlib import Path
from datetime import date

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUT = Path.cwd() / "ТЗ_для_нейросети_исправление_редакторских_проверок_статья_1.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
PALE_BLUE = "E8EEF5"
LIGHT_BLUE = "F3F7FB"
PALE_AMBER = "FFF4CE"
PALE_RED = "FDE9E7"
PALE_GREEN = "EAF4EA"
GRAY = "666666"
LIGHT_GRAY = "F2F4F7"
WHITE = "FFFFFF"
BLACK = "000000"


def set_run_font(run, name="Calibri", size=None, bold=None, italic=None, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn(f"w:{attr}"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)
    return run


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_geometry(table, widths_dxa, indent_dxa=120):
    total = sum(widths_dxa)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(total))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_dxa))
    tbl_ind.set(qn("w:type"), "dxa")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = tr_pr.find(qn("w:cantSplit"))
        if cant_split is None:
            cant_split = OxmlElement("w:cantSplit")
            tr_pr.append(cant_split)
        for idx, cell in enumerate(row.cells):
            width = widths_dxa[idx]
            cell.width = Inches(width / 1440)
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(width))
            tc_w.set(qn("w:type"), "dxa")
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = tr_pr.find(qn("w:tblHeader"))
    if tbl_header is None:
        tbl_header = OxmlElement("w:tblHeader")
        tr_pr.append(tbl_header)
    tbl_header.set(qn("w:val"), "true")


def set_paragraph_shading(paragraph, fill):
    ppr = paragraph._p.get_or_add_pPr()
    shd = ppr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        ppr.append(shd)
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")


def set_paragraph_border(paragraph, color=BLUE, size=16, side="left"):
    ppr = paragraph._p.get_or_add_pPr()
    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        ppr.append(pbdr)
    border = OxmlElement(f"w:{side}")
    border.set(qn("w:val"), "single")
    border.set(qn("w:sz"), str(size))
    border.set(qn("w:space"), "8")
    border.set(qn("w:color"), color)
    pbdr.append(border)


def add_field(paragraph, instruction):
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    value = OxmlElement("w:t")
    value.text = "1"
    value_run = OxmlElement("w:r")
    value_run.append(value)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for element in (begin, instr, separate):
        run = OxmlElement("w:r")
        run.append(element)
        paragraph._p.append(run)
    paragraph._p.append(value_run)
    run = OxmlElement("w:r")
    run.append(end)
    paragraph._p.append(run)


def omml_text(text, normal=False):
    run = OxmlElement("m:r")
    if normal:
        rpr = OxmlElement("m:rPr")
        nor = OxmlElement("m:nor")
        rpr.append(nor)
        run.append(rpr)
    node = OxmlElement("m:t")
    node.text = text
    run.append(node)
    return run


def omml_sub(base, sub):
    node = OxmlElement("m:sSub")
    e = OxmlElement("m:e")
    e.append(omml_text(base))
    s = OxmlElement("m:sub")
    s.append(omml_text(sub, normal=True))
    node.extend((e, s))
    return node


def omml_abs(children):
    delim = OxmlElement("m:d")
    dpr = OxmlElement("m:dPr")
    beg = OxmlElement("m:begChr")
    beg.set(qn("m:val"), "|")
    end = OxmlElement("m:endChr")
    end.set(qn("m:val"), "|")
    dpr.extend((beg, end))
    e = OxmlElement("m:e")
    for child in children:
        e.append(child)
    delim.extend((dpr, e))
    return delim


def add_equation(doc, elements, after=8):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(after)
    math_para = OxmlElement("m:oMathPara")
    math_para_pr = OxmlElement("m:oMathParaPr")
    jc = OxmlElement("m:jc")
    jc.set(qn("m:val"), "center")
    math_para_pr.append(jc)
    math_para.append(math_para_pr)
    math = OxmlElement("m:oMath")
    for element in elements:
        math.append(element)
    math_para.append(math)
    p._p.append(math_para)
    return p


def add_para(doc, text="", bold_lead=None, italic=False, color=BLACK, after=6, keep=False):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.keep_together = keep
    if bold_lead and text.startswith(bold_lead):
        set_run_font(p.add_run(bold_lead), bold=True, color=color)
        set_run_font(p.add_run(text[len(bold_lead):]), italic=italic, color=color)
    else:
        set_run_font(p.add_run(text), italic=italic, color=color)
    return p


def add_bullet(doc, text, level=0, bold_lead=None, after=4):
    style = "List Bullet" if level == 0 else "List Bullet 2"
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.keep_together = True
    if bold_lead and text.startswith(bold_lead):
        set_run_font(p.add_run(bold_lead), bold=True)
        set_run_font(p.add_run(text[len(bold_lead):]))
    else:
        set_run_font(p.add_run(text))
    return p


def add_number(doc, text, bold_lead=None):
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.keep_together = True
    if bold_lead and text.startswith(bold_lead):
        set_run_font(p.add_run(bold_lead), bold=True)
        set_run_font(p.add_run(text[len(bold_lead):]))
    else:
        set_run_font(p.add_run(text))
    return p


def add_callout(doc, label, text, fill=LIGHT_BLUE, border=BLUE):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.14)
    p.paragraph_format.right_indent = Inches(0.08)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_together = True
    p.paragraph_format.keep_with_next = True
    set_paragraph_shading(p, fill)
    set_paragraph_border(p, border)
    set_run_font(p.add_run(label + "  "), bold=True, color=DARK_BLUE)
    set_run_font(p.add_run(text), color=BLACK)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(text, style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    return p


def add_label_value(doc, label, value):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.1
    set_run_font(p.add_run(label + ": "), bold=True, color=DARK_BLUE)
    set_run_font(p.add_run(value))
    return p


def add_issue(doc, number, title, priority, problem, works, artifacts, acceptance):
    add_heading(doc, f"6.{number}. {title}", 2)
    add_callout(doc, f"Приоритет {priority}.", problem, fill=PALE_RED if priority == "P0" else PALE_AMBER)
    add_heading(doc, "Что должна сделать нейросеть", 3)
    for item in works:
        add_number(doc, item)
    add_heading(doc, "Обязательные артефакты", 3)
    for item in artifacts:
        add_bullet(doc, item)
    add_heading(doc, "Критерии приёмки", 3)
    for item in acceptance:
        add_bullet(doc, item)


doc = Document()
doc.settings.odd_and_even_pages_header_footer = False

# Page geometry: compact_reference_guide preset, Letter, 1-inch margins.
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = Inches(1)
section.bottom_margin = Inches(1)
section.left_margin = Inches(1)
section.right_margin = Inches(1)
section.header_distance = Inches(0.42)
section.footer_distance = Inches(0.42)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Calibri"
normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
normal.font.size = Pt(11)
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.25

for name, size, color, before, after in (
    ("Heading 1", 16, BLUE, 18, 10),
    ("Heading 2", 13, BLUE, 14, 7),
    ("Heading 3", 12, DARK_BLUE, 10, 5),
):
    style = styles[name]
    style.font.name = "Calibri"
    style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor.from_string(color)
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)
    style.paragraph_format.keep_with_next = True

for style_name, left, hanging in (
    ("List Bullet", 0.375, 0.188),
    ("List Bullet 2", 0.625, 0.188),
    ("List Number", 0.375, 0.188),
):
    style = styles[style_name]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    style.paragraph_format.left_indent = Inches(left)
    style.paragraph_format.first_line_indent = Inches(-hanging)
    style.paragraph_format.space_after = Pt(4)
    style.paragraph_format.line_spacing = 1.25

# Minimal footer: a centered page field renders consistently in Word 2016.
footer = section.footer
fp = footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
fp.paragraph_format.space_before = Pt(0)
add_field(fp, "PAGE")

# First-page memo masthead.
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(18)
p.paragraph_format.space_after = Pt(3)
set_run_font(p.add_run("ТЕХНИЧЕСКОЕ ЗАДАНИЕ"), size=10, bold=True, color=BLUE)

p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(6)
p.paragraph_format.keep_with_next = True
set_run_font(
    p.add_run("Нейросетевой агент для закрытия редакторских проверок первой статьи"),
    size=23,
    bold=True,
    color=BLACK,
)

p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(15)
set_run_font(
    p.add_run("Ревалидация пространства токов, переходных процессов и гистерезиса"),
    size=13,
    color=GRAY,
)

add_label_value(doc, "Источник замечаний", "раздел «Редакторские проверки перед подачей» в файле «Три_раздела_Результаты_для_статей.md», пункты 89–96")
add_label_value(doc, "Назначение", "исполняемая постановка задачи для исследовательского AI-агента, имеющего доступ к коду симулятора, данным и вычислительной среде")
add_label_value(doc, "Версия", "1.0")
add_label_value(doc, "Дата", "30 августа 2026 г.")

add_callout(
    doc,
    "Главное правило.",
    "Нейросеть не должна просто удалить редакторские замечания или переписать их более мягко. Каждый пункт считается закрытым только после появления проверяемых данных, статистики, рисунков и связи «утверждение → исходный файл → запуск → версия кода». Если воспроизводимость невозможна, агент обязан зафиксировать блокировку и ослабить утверждение рукописи, а не выдумывать результат.",
    fill=PALE_BLUE,
)

add_heading(doc, "1. Цель и ожидаемый результат", 1)
add_para(
    doc,
    "Разработать и выполнить процедуру, которая исправит восемь редакторских проверок первой статьи: восстановит согласованный набор данных для узкого токового скана, отделит независимые прогоны, унифицирует трактовку метрики M, повторит парные эксперименты по гистерезису, построит валидную карту переходов и проверит стратегии уменьшения зависимости от предыстории.",
)
add_para(doc, "Итогом работы должны стать:")
for item in (
    "новый неизменяемый каталог подтверждающих запусков с per-seed данными и манифестами;",
    "автоматически воспроизводимые рисунки, таблицы и численные значения первой статьи;",
    "статистический отчёт с доверительными интервалами, поправками на множественные сравнения и корректной обработкой цензурирования;",
    "предлагаемый патч к тексту статьи, в котором сила каждого вывода соответствует данным;",
    "машиночитаемая карта доказательств и отчёт о прохождении критериев приёмки.",
):
    add_bullet(doc, item)

add_heading(doc, "2. Роль и режим работы нейросети", 1)
add_para(doc, "Нейросеть действует как автономный исследовательский агент, совмещающий роли аудитора данных, инженера вычислительного эксперимента, статистика и научного редактора.")
for item in (
    "Сначала проверять происхождение кода и данных; только затем запускать вычисления.",
    "Работать в копиях и новых каталогах; существующие CSV, JSON, рисунки и рукопись не перезаписывать.",
    "Все решения, исключения, ошибки и отклонения протокола записывать в журнал запуска.",
    "Отделять разведочный анализ от подтверждающего; подтверждающие seed и гипотезы фиксировать заранее.",
    "При недостатке входов возвращать статус BLOCKED с точным перечнем недостающих объектов и минимальным способом разблокировки.",
    "Не интерпретировать классификационный скор M как вероятность без отдельной калибровки.",
):
    add_bullet(doc, item)

add_heading(doc, "3. Границы задачи", 1)
add_heading(doc, "3.1. Входит в задачу", 2)
for item in (
    "пункты редакторской проверки 89–96 и все связанные результаты v5, v6 и v7;",
    "повторный запуск симуляций, если исходный узкий набор не удаётся восстановить;",
    "регенерация рисунков и чисел статьи из единого run_id;",
    "проверка робастности выводов к порогу M и длине окна M_dyn;",
    "экспериментальное сравнение стратегий компенсации гистерезиса либо явное снятие сильного утверждения;",
    "подготовка предложенных редакторских правок без прямого изменения исходной рукописи.",
):
    add_bullet(doc, item)

add_heading(doc, "3.2. Не входит в задачу", 2)
for item in (
    "создание новых данных по изображениям или агрегированным графикам;",
    "подгонка порога, числа seed или набора токов после просмотра подтверждающего результата;",
    "перенос выводов позднего эксперимента comp_hyst в статью 1 без доказанной эквивалентности постановок;",
    "автоматическое удаление раздела редакторских проверок до прохождения всех обязательных критериев;",
    "изменение исходных файлов data_v6, data_v7 и текущих рисунков.",
):
    add_bullet(doc, item)

add_heading(doc, "4. Исходное состояние и известные дефекты", 1)
add_para(doc, "Агент должен принять следующие факты как исходные гипотезы аудита и подтвердить их чтением файлов, а не слепо копировать в отчёт.")

rows = [
    ("P0", "Несовпадение v6", "Текущий data_v6 относится к 0–1600 пА и порогу 0,5, а рисунки — к серии 0–20 пА и порогу 0,7."),
    ("P1", "Иерархия L0→L1→L2", "Широкий L0 не имеет hot points, но L1/L2 возвращаются к малым токам; непрерывное сужение не доказано."),
    ("P2", "Пилот v5", "Нет полного совпадающего набора L1/L2; независимое подтверждение отсутствует."),
    ("P1", "Порог M", "В сериях использовались 0,5–0,7; площади и топология напрямую несопоставимы."),
    ("P1", "Смысл M", "M — классификационный скор, пока не доказана его вероятностная калибровка."),
    ("P0", "Парность v7", "Заявленная per-seed таблица отсутствует; абсолютный H положительно смещён и скрывает знак."),
    ("P0", "Карта переходов", "Стартовое состояние не сформировано; T_settle часто не определено и ошибочно ограничено 3000 мс."),
    ("P0", "Преодоление гистерезиса", "Прямого сравнительного эксперимента стратегий нет; сильный вывод не поддержан."),
]
table = doc.add_table(rows=1, cols=3)
table.style = "Table Grid"
table.rows[0].cells[0].text = "Приоритет"
table.rows[0].cells[1].text = "Проверка"
table.rows[0].cells[2].text = "Суть дефекта"
for cell in table.rows[0].cells:
    set_cell_shading(cell, PALE_BLUE)
    for p0 in cell.paragraphs:
        for run in p0.runs:
            set_run_font(run, bold=True, color=DARK_BLUE)
for priority, check, defect in rows:
    cells = table.add_row().cells
    for idx, text in enumerate((priority, check, defect)):
        cells[idx].text = text
        for p0 in cells[idx].paragraphs:
            p0.paragraph_format.space_after = Pt(2)
            p0.paragraph_format.line_spacing = 1.05
            for run in p0.runs:
                set_run_font(run, size=9.5, bold=(idx == 0))
    if priority == "P0":
        set_cell_shading(cells[0], PALE_RED)
    elif priority == "P1":
        set_cell_shading(cells[0], PALE_AMBER)
repeat_table_header(table.rows[0])
set_table_geometry(table, [1500, 1900, 5960])

add_heading(doc, "5. Обязательные входы и шлюз воспроизводимости", 1)
add_heading(doc, "5.1. Требуемые входы", 2)
for item in (
    "исходный репозиторий модели и симулятора с commit hash;",
    "файлы окружения и версии зависимостей;",
    "команды запуска v6 и v7, включая модули experiment/run_v6_long_dynamics.py, experiment/stimulus.py, experiment/v7/sim_api.py, metrics_transient.py, runner.py и figures.py либо их актуальные аналоги;",
    "модель классификатора M, перечень признаков, hash весов и описание обучающей выборки;",
    "исходные per-seed traces или воспроизводимый способ их получить;",
    "текущие отчёты v6/v7, CSV/JSON и рисунки как объекты аудита, но не как единственный источник истины.",
):
    add_bullet(doc, item)

add_callout(
    doc,
    "Фактический блокер текущей папки.",
    "В рабочем каталоге не обнаружены файлы .py или .ipynb с кодом симулятора, хотя отчёты ссылаются на модули experiment/v6 и experiment/v7. Поэтому нейросеть обязана начать с поиска оригинального репозитория, commit и окружения. Восстанавливать сырые данные из рисунков запрещено.",
    fill=PALE_AMBER,
    border="C58C00",
)

add_heading(doc, "5.2. Шлюз Stage 0: происхождение данных", 2)
for item in (
    "Вычислить SHA-256 для кода, конфигураций, модели M и всех входных данных.",
    "Создать provenance_report.json с source_commit, environment_lock, command_template, model_hash и найденными run_id.",
    "Провести минимальный smoke test на одном seed и подтвердить, что схема выходов совпадает с ожидаемой.",
    "Если хотя бы код, модель или конфигурация не идентифицированы, прекратить экспериментальную часть и создать BLOCKED_PROVENANCE.md.",
):
    add_number(doc, item)

add_heading(doc, "5.3. Структура новых результатов", 2)
add_para(doc, "Все новые артефакты сохранять только в:")
add_callout(doc, "Корневой каталог", "article1_revalidation/<YYYYMMDD_HHMMSS_commit>/", fill=PALE_GREEN, border="548235")
for item in (
    "raw/ — неизменяемые per-seed трассы;",
    "processed/ — производные CSV и JSON;",
    "figures/ — только рисунки, построенные из processed текущего run_id;",
    "stats/ — планы, оценки эффектов, интервалы и поправки;",
    "manuscript_patch/ — предлагаемые правки текста, подписей и таблиц;",
    "qa/ — тесты, хеши, карта доказательств и итоговый статус.",
):
    add_bullet(doc, item)

add_heading(doc, "6. Детализированные работы по редакторским проверкам", 1)

add_issue(
    doc, 1, "Восстановить согласованный узкий набор v6", "P0",
    "В одном каталоге смешаны широкий поздний прогон и узкая серия, поэтому текущие числа и рисунки не образуют единой доказательной цепочки.",
    [
        "Найти оригинальный output узкого запуска 0–20 пА в резервных копиях, кэше или исходном проекте.",
        "Проверить профиль набора: tracing при фиксированном I_ext = 10 пА, 51 значение I_flex от 0 до 20 пА с шагом 0,4 пА и пять seed; L0 — сетка 11×11.",
        "Если исходный набор не найден, повторить узкий эксперимент по зафиксированному протоколу и полностью регенерировать текст, числа и рисунки. Число 573 и прежний центр не считать целевыми значениями для подгонки.",
        "Сохранять результат каждого seed и агрегировать отдельным воспроизводимым шагом.",
        "Построить artifact_index.json, связывающий каждый рисунок и численное утверждение с конкретными входами и их SHA-256.",
    ],
    [
        "runs/v6_dc_0_20_<run_id>/manifest.json;",
        "tracing_per_seed.csv, L0_per_seed.csv, L1_per_seed.csv, L2_per_seed.csv;",
        "агрегированные tracing_data.csv, L0_data.csv, L1_data.csv, L2_data.csv;",
        "analysis.json, threshold_definition.json, artifact_index.json;",
        "полностью регенерированные основные рисунки и reproduction_report.md.",
    ],
    [
        "Все основные рисунки, таблицы и числа статьи ссылаются на один run_id.",
        "У tracing ровно 51 уникальное значение I_flex 0–20 пА с шагом 0,4 пА и полный набор из пяти seed.",
        "L0 содержит 121 уникальную пару токов; каждая точка L1/L2 имеет parent_point_id предыдущего уровня.",
        "Долговременные точки являются проверяемым подмножеством matching L2, а не отдельным несвязанным набором.",
        "Чистая регенерация не читает смешанный текущий каталог data_v6.",
    ],
)

add_issue(
    doc, 2, "Исправить логику многоуровневого сужения", "P1",
    "Широкий L0 не обнаружил hot zones, но последующие уровни содержат точки у малых токов. Вероятны старый кэш, fallback-центры или смешение запусков; шаг 160 пА также не способен обнаружить область шириной около 10 пА.",
    [
        "Запретить запуск L1, если набор родительских hot zones пуст.",
        "Добавить поля run_id, protocol_id, point_id, parent_point_id и parent_level в каждую строку refinement.",
        "Добавить тест no_hot_zone: при нуле горячих точек L1/L2 должны быть пустыми, а запуск — завершён с явным статусом.",
        "Если широкий диапазон нужен, использовать составную сетку: плотную в 0–50 пА и более редкую выше 50 пА либо адаптивное семплирование.",
        "Отделить широкий прогон от узкого и не использовать его как основной источник выводов статьи 1.",
    ],
    [
        "runs/v6_dc_0_1600_<run_id>/;",
        "refinement_lineage.csv;",
        "grid_coverage_report.json;",
        "автотесты test_no_hot_zone и test_refinement_parentage;",
        "отдельный exploratory_report.md для широкого скана.",
    ],
    [
        "Нет ни одной точки L1/L2 без допустимого родителя.",
        "Пустой L0 останавливает refinement до L1.",
        "Широкий скан не пропускает область 7–20 пА только из-за шага сетки.",
        "Основные выводы статьи не используют смешанные широкие L0/L1/L2.",
    ],
)

add_issue(
    doc, 3, "Определить статус пилота v5", "P2",
    "Пилот v5 имеет неполные L1/L2 и панели no data, поэтому не является независимым подтверждением.",
    [
        "Выбрать один из двух заранее описанных путей: исключение v5 из доказательной цепочки или полная независимая репликация.",
        "При исключении удалить численные ссылки на v5 из основной и дополнительной рукописи, сохранив его только как неподтверждённый пилот.",
        "При репликации создать полный per-seed набор L0/L1/L2, манифест и воспроизводимые рисунки по той же схеме, что для v6.",
    ],
    [
        "claim_evidence_map.json с нулём основных выводов, опирающихся на v5; либо",
        "полный каталог runs/v5_<run_id>/ с per-seed данными и без панелей no data.",
    ],
    [
        "Либо v5 полностью исключён из доказательной цепочки, либо все его панели и числа воспроизводятся из одного полного набора.",
        "Нельзя использовать v5 только как риторическое «независимое подтверждение».",
    ],
)

add_issue(
    doc, 4, "Унифицировать порог M и выполнить анализ чувствительности", "P1",
    "Порог менялся между 0,5 и 0,7 и смешивался с техническими критериями refinement; это влияет на площадь, топологию и прохождение режимов.",
    [
        "До подтверждающего анализа зафиксировать первичный порог M_th = 0,70.",
        "Отделить порог классификации от технических критериев перехода L0→L1→L2.",
        "На полном matching L2 пересчитать площадь, число точек, компоненты 4- и 8-соседства, центр, PCA, долговременный pass rate и веточные пересечения при M_th от 0,50 до 0,90 с шагом 0,05.",
        "Если вывод меняется в диапазоне 0,60–0,80, явно назвать его порогозависимым и убрать универсальную формулировку.",
    ],
    [
        "threshold_definition.json;",
        "threshold_sensitivity.csv и threshold_sensitivity.png;",
        "контуры областей при первичном и чувствительных порогах;",
        "обновлённые численные фрагменты рукописи.",
    ],
    [
        "Все основные pass/fail и площади рассчитаны при одном первичном пороге.",
        "Порог выбран до анализа подтверждающей выборки либо на независимой калибровочной части.",
        "Анализ чувствительности полностью воспроизводим и не смешивает run_id.",
    ],
)

add_para(doc, "Первичный критерий рабочего режима задаётся уравнением:")
add_equation(doc, [omml_text("M"), omml_text(" ≥ "), omml_sub("M", "th"), omml_text(" = 0,70")])

add_issue(
    doc, 5, "Зафиксировать корректный смысл метрики M", "P1",
    "Выход HistGB использовался как вероятность без сохранённой калибровки, model card и отдельной проверки 1-секундных переходных окон; 90 пА находится вне подтверждённого диапазона.",
    [
        "Во всей рукописи называть M классификационным скором, если вероятностная калибровка не выполнена.",
        "Создать metric_model_card.md: модель, признаки, обучающий диапазон, hash, ограничения и допустимые окна.",
        "Для вероятностной интерпретации сформировать независимую слепо размеченную выборку, разделённую по исходным симуляциям на calibration и test; выполнить Platt или isotonic calibration только на calibration.",
        "Отдельно проверить окна 1, 2 и 5 с и OOD-режимы. Значение M при 90 пА не использовать как подтверждающий endpoint до такой проверки.",
    ],
    [
        "metric_model_card.md;",
        "manual_labels.csv и межэкспертное согласие;",
        "metric_validation.json;",
        "ROC, PR и reliability diagrams;",
        "window_length_validation.csv и ood_validation.csv.",
    ],
    [
        "Если остаётся термин «скор», вероятность нигде не заявляется, а 90 пА помечается OOD.",
        "Если заявляется вероятность: ECE ≤ 0,05, calibration slope 0,8–1,2 и отсутствие утечки исходных симуляций между train/calibration/test.",
        "M_dyn допускается как количественный endpoint только после отдельной валидации 1-секундных окон.",
    ],
)

add_issue(
    doc, 6, "Восстановить парные данные v7 и заменить смещённую оценку H", "P0",
    "Групповые средние не позволяют парный анализ. Абсолютная разность H всегда неотрицательна, скрывает направление и положительно смещена даже при отсутствии направленного эффекта.",
    [
        "Восстановить исходные per-seed результаты либо повторить протокол на новых seed.",
        "Для каждого seed сохранить M фазы 1 и фазы 3, подписанную ΔM, абсолютную H, частоту, jerk и причины исключения.",
        "Добавить sham-контроль без экскурсии к высокому току, чтобы отделить зависимость от предыстории от обычного временного дрейфа.",
        "Для плотной лестницы сохранить обе ветви каждого seed и рассчитать signed и absolute loop area на уровне seed.",
        "В подтверждающей части использовать не менее 60 новых парных seed; при невозможности — выполнить power analysis и обосновать меньший объём до запуска.",
        "Применить парный permutation test с 100 000 перестановок для основной гипотезы; локальные сравнения скорректировать методом Holm. Представить 95% bootstrap CI.",
    ],
    [
        "data_v7/per_seed_metrics.csv;",
        "data_v7/dense_hysteresis_per_seed.csv;",
        "data_v7/sham_control_per_seed.csv;",
        "power_analysis.json и paired_hysteresis_stats.json;",
        "paired-slope plot, индивидуальные петли и веточные разности с 95% CI.",
    ],
    [
        "Для каждого seed присутствуют обе сравниваемые фазы и обе ветви; агрегаты воспроизводятся из per-seed строк.",
        "Основной тест использует excess-effect «экскурсия минус sham» и сохраняет знак.",
        "Направленный гистерезис заявляется только при устойчивом знаке signed-effect или signed loop area.",
        "Если значима только абсолютная H, результат называется «зависимостью от предыстории» или «мультистабильностью», но не направленным гистерезисом.",
    ],
)

add_para(doc, "Обязательные per-seed оценки должны быть заданы как настоящие парные величины:")
add_equation(doc, [omml_text("ΔM = "), omml_sub("M", "3"), omml_text(" − "), omml_sub("M", "1")])
add_equation(doc, [omml_text("H = "), omml_abs([omml_sub("M", "3"), omml_text(" − "), omml_sub("M", "1")])])
add_equation(doc, [omml_sub("ΔM", "excess"), omml_text(" = "), omml_sub("ΔM", "excursion"), omml_text(" − "), omml_sub("ΔM", "sham")])
add_equation(doc, [omml_sub("A", "signed"), omml_text(" = ∮ M(I) dI")])

add_issue(
    doc, 7, "Перестроить карту переходов между сформированными режимами", "P0",
    "Короткое предварительное удержание не сформировало исходное состояние; пропуски T_settle были превращены в число 3000 мс, что смешало цензурирование с измерением.",
    [
        "Разделить activation map из неустановившегося состояния и карту переходов между подтверждёнными устойчивыми режимами.",
        "Перед переключением адаптивно удерживать стартовый ток до M_dyn ≥ 0,70 в течение 1 с, малого тренда, диапазона M ≤ 0,10 и стабильной частоты; максимальное ожидание — 12 с.",
        "После переключения наблюдать 10 с. Успешное восстановление — M_dyn ≥ 0,70 непрерывно не менее 500 мс.",
        "Если критерий не достигнут, ставить censored = true; не заменять значение дедлайном.",
        "Подтверждающая матрица: 5×5 пар для токов 10, 12, 14, 16 и 19 пА, по 40 новых seed на пару. Более широкий диапазон оставить вторичным.",
        "Оценить settle probability, Kaplan–Meier curves и restricted mean settling time; для каждой ячейки показать число пригодных стартов и долю цензурирования.",
    ],
    [
        "transition_protocol_manifest.json;",
        "transition_per_seed.csv с precondition_pass, stationary_start, censored и censor_time;",
        "transition_survival.csv;",
        "отдельные activation map и established-state transition map;",
        "coverage map и число пригодных seed в каждой ячейке.",
    ],
    [
        "Безопасной ячейка называется только при ≥90% пригодных стартов и ≥90% восстановлений к deadline.",
        "Медианный провал ΔM_drop ≤ 0,10; доверительные интервалы показаны для success rate и времени восстановления.",
        "Цензурирование хранится и анализируется явно; число 3000 мс не подставляется как наблюдаемое T_settle.",
        "Карта в основной статье ограничена диапазоном, где валидирован классификатор M.",
    ],
)

add_issue(
    doc, 8, "Проверить стратегии уменьшения гистерезиса", "P0",
    "Наблюдение ветвей и выбор благоприятного направления не доказывают преодоление гистерезиса. Нужен прямой парный эксперимент либо отказ от сильной формулировки.",
    [
        "На одинаковых seed сравнить: прямой возврат; reset через 0 пА; плавную рампу; history-aware подход с благоприятной стороны; замкнутую коррекцию по M_dyn; невозмущённый контроль.",
        "Использовать целевые токи 12, 14, 16 и 19 пА; 25 пА разрешён как дополнительный. Порядок условий рандомизировать либо начинать каждое условие из идентичного сохранённого состояния.",
        "Разделить seed на development для настройки контроллера и confirmatory для оценки; параметры после открытия confirmatory не менять.",
        "Основные endpoints: нормированная площадь петли на seed, расстояние от эталонной ветви, вероятность M ≥ 0,70 после возврата. Вторичные: T_settle, jerk, управляющая доза и длительное удержание.",
        "Если критерии сильного утверждения не выполнены, заменить «гистерезис преодолён» на «исследована стратегия выбора/смещения ветви» и опубликовать отрицательный результат.",
    ],
    [
        "hysteresis_interventions_per_seed.csv;",
        "controller_manifest.json и controller_traces;",
        "hysteresis_intervention_stats.json;",
        "парное сравнение петель и trade-off «площадь — jerk — управляющая доза»;",
        "decision_log.md с выбранной допустимой формулировкой вывода.",
    ],
    [
        "Для минимально положительного вывода: площадь уменьшается ≥25% ИЛИ медиана M улучшается ≥0,15 ИЛИ success rate растёт ≥20 п.п.; 95% CI исключает отсутствие улучшения; эффект есть минимум при двух токах; jerk не ухудшается более чем на 10%.",
        "Для формулировки «гистерезис преодолён»: медианное уменьшение площади ≥50%, нижняя граница 95% CI ≥25%, восстановление ≥80% и на ≥20 п.п. выше контроля, эффект не менее чем при трёх целевых токах.",
        "Результат не зависит от единственного seed и сохраняется на заранее отложенной confirmatory выборке.",
    ],
)

add_heading(doc, "7. Единый экспериментальный и статистический протокол", 1)
add_heading(doc, "7.1. Единица анализа и разбиение", 2)
for item in (
    "Независимая единица анализа — seed, а не окно времени и не строка агрегированного CSV.",
    "Все повторные измерения одного seed остаются связанными и анализируются парно либо иерархически.",
    "Development и confirmatory seed не пересекаются; список confirmatory seed и первичные endpoints фиксируются до запуска.",
    "Исключение seed допускается только по заранее заданным техническим причинам и показывается в flow-диаграмме.",
):
    add_bullet(doc, item)

add_heading(doc, "7.2. Рекомендуемые объёмы", 2)
for item in (
    "узкий v6: исходный протокол минимум пять seed на точку для восстановления карты; долговременная проверка — независимые seed, а не только seed 0;",
    "парный гистерезис v7: 60 новых seed на подтверждающий набор;",
    "карта переходов 5×5: 40 новых seed на пару;",
    "интервенции: power analysis по development-оценкам; базовый ориентир — не менее 40 confirmatory seed на стратегию и ток в парном дизайне.",
):
    add_bullet(doc, item)

add_heading(doc, "7.3. Методы анализа", 2)
for item in (
    "Эффекты представлять как оценку, 95% CI и размер эффекта; p-value без размера эффекта недостаточен.",
    "Парные непрерывные оценки: permutation test или bootstrap на разностях; робастность проверить Wilcoxon/mixed-effects моделью.",
    "Доли успеха: парный McNemar либо иерархическая логистическая модель.",
    "Локальные сравнения по токам: Holm; одна заранее объявленная глобальная гипотеза — без постфактум выбора токов.",
    "T_settle: анализ времени до события с правым цензурированием, Kaplan–Meier и RMST; среднее после подстановки дедлайна запрещено.",
    "Для OOD: основной высокий ток 20 пА, вторичные стресс-тесты 30/50/70/90 пА. Если эффект возникает только после 90 пА, формулировать как память после экстремального возмущения.",
):
    add_bullet(doc, item)

add_heading(doc, "7.4. Правила против переобучения вывода", 2)
for item in (
    "Не менять M_th, длительность окон, набор токов и способ агрегации после просмотра confirmatory данных.",
    "Не выбирать наиболее выгодную стратегию и затем тестировать её на тех же seed без поправки.",
    "Показывать все запланированные условия, включая отрицательные и цензурированные результаты.",
    "Любой exploratory результат маркировать и не использовать как единственное основание основного вывода.",
):
    add_bullet(doc, item)

add_heading(doc, "8. Контракт файлов и схем данных", 1)
add_heading(doc, "8.1. manifest.json", 2)
add_para(doc, "Каждый запуск должен содержать как минимум:")
for item in (
    "run_id, protocol_id, created_at, source_commit, dirty_worktree, command;",
    "Python/пакеты/ОС/CPU, dt, длительности фаз и окна анализа;",
    "все токи, диапазоны, шаги сеток, шум и параметры модели;",
    "полный список seed и правило разбиения development/confirmatory;",
    "model_hash, feature_schema_hash, metric_threshold, classifier_valid_domain;",
    "SHA-256 входов и перечень производных артефактов.",
):
    add_bullet(doc, item)

add_heading(doc, "8.2. Минимальная схема per-seed CSV", 2)
for item in (
    "идентификация: run_id, protocol_id, seed, condition_id, point_id, parent_point_id;",
    "управление: I_start, I_target, I_high, direction, strategy, hold_ms;",
    "метрики: M_pre, M_post, delta_M, H_abs, M_drop, frequency, jerk, loop_area_signed, loop_area_abs;",
    "переход: precondition_pass, settle_event, T_settle_ms, censored, censor_time_ms;",
    "качество: valid_trace, exclusion_reason, source_trace_sha256.",
):
    add_bullet(doc, item)

add_heading(doc, "8.3. Связь утверждений с доказательствами", 2)
add_para(doc, "Файл article1_claim_evidence_map.json должен содержать для каждого численного утверждения и рисунка:")
for item in (
    "стабильный claim_id и точную цитату предлагаемого текста;",
    "run_id и source_commit;",
    "пути к raw/processed файлам и их SHA-256;",
    "имя функции/команды, построившей статистику или рисунок;",
    "статус supported, qualified, rejected или blocked;",
    "разрешённую силу формулировки и причину ограничения.",
):
    add_bullet(doc, item)

add_heading(doc, "9. Автоматический контроль качества", 1)
add_para(doc, "Нейросеть должна реализовать и запустить проверки; результат каждой записать в article1_validation_report.json.")
for item in (
    "provenance_complete — код, окружение, команда и модель имеют версии и хеши;",
    "run_isolation — ни один рисунок не читает файлы другого run_id;",
    "narrow_grid_exact — tracing и L0 соответствуют зафиксированной узкой сетке;",
    "refinement_lineage_valid — все L1/L2 имеют допустимых родителей;",
    "no_hot_zone_stops — пустой L0 не порождает L1/L2;",
    "threshold_consistent — основные результаты используют M_th = 0,70;",
    "per_seed_pairing_complete — пары фаз/ветвей полны, дубликатов нет;",
    "sham_control_present — основной hysteresis endpoint скорректирован на дрейф;",
    "censoring_preserved — пропуски T_settle не превращены в deadline;",
    "figure_inputs_hashed — у каждой панели есть проверяемые входы;",
    "numbers_reproduce — числа текста пересчитываются из processed;",
    "claim_strength_valid — ни одно сильное утверждение не превышает доказательства.",
):
    add_bullet(doc, item)

add_callout(
    doc,
    "Правило итогового статуса.",
    "PASS допускается только при прохождении всех P0 и P1 проверок. P2 по v5 может быть закрыт корректным исключением пилота. Если хоть один P0 остаётся неподтверждённым, итоговый статус — FAIL или BLOCKED, а не частичный PASS.",
    fill=PALE_AMBER,
    border="C58C00",
)

add_heading(doc, "10. Правила редакторского исправления первой статьи", 1)
add_para(doc, "После завершения анализа агент не изменяет исходный документ напрямую. Он создаёт manuscript_patch/proposed_article1_patch.md и diff_report.md.")
for item in (
    "Удалять конкретную редакторскую проверку только после PASS соответствующего критерия и добавления claim_id.",
    "Обновлять все числа, подписи и размеры выборок по новому run_id; старые значения не сохранять ради совпадения.",
    "Сохранять термин «классификационный скор M», пока вероятностная калибровка не прошла критерии.",
    "Использовать «зависимость от предыстории» при значимой абсолютной, но ненаправленной разнице.",
    "Использовать «гистерезис уменьшен» только при выполнении минимального критерия интервенции; «гистерезис преодолён» — только при сильном критерии.",
    "Не называть переходы безопасными без сформированного стартового режима, высокой доли восстановления и корректного survival-анализа.",
    "Привести формулы в Word как объекты уравнений; запрещены скриншоты формул и строки с необработанной LaTeX-разметкой.",
):
    add_bullet(doc, item)

add_heading(doc, "11. Условия закрытия каждого редакторского пункта", 1)
closures = [
    ("89", "Один узкий v6 run_id, полные per-seed CSV, восстановленные/пересчитанные рисунки и числа."),
    ("90", "Доказанная lineage L0→L1→L2; пустой L0 останавливает refinement; широкий скан отделён."),
    ("91", "v5 либо полностью реплицирован, либо исключён из доказательной цепочки."),
    ("92", "Первичный M_th = 0,70 и полный анализ чувствительности 0,50–0,90."),
    ("93", "M везде назван скором либо прошёл независимую калибровку; M_dyn и OOD проверены отдельно."),
    ("94", "Есть полная per-seed таблица, signed ΔM, sham-контроль, loop area и парная статистика."),
    ("95", "Новая established-state карта с адаптивным preconditioning и survival-анализом цензурированных T_settle."),
    ("96", "Либо парный эксперимент доказал уменьшение/преодоление по заданным критериям, либо сильная формулировка снята."),
]
table = doc.add_table(rows=1, cols=2)
table.style = "Table Grid"
table.rows[0].cells[0].text = "Пункт"
table.rows[0].cells[1].text = "Достаточное условие закрытия"
for cell in table.rows[0].cells:
    set_cell_shading(cell, PALE_BLUE)
    for p0 in cell.paragraphs:
        for run in p0.runs:
            set_run_font(run, bold=True, color=DARK_BLUE)
for point, condition in closures:
    cells = table.add_row().cells
    cells[0].text = point
    cells[1].text = condition
    for idx, cell in enumerate(cells):
        for p0 in cell.paragraphs:
            p0.paragraph_format.space_after = Pt(2)
            p0.paragraph_format.line_spacing = 1.1
            for run in p0.runs:
                set_run_font(run, size=10, bold=(idx == 0))
repeat_table_header(table.rows[0])
set_table_geometry(table, [1050, 8310])

add_heading(doc, "12. Итоговые поставляемые артефакты", 1)
for item in (
    "article1_revalidation/<run_id>/ — полный неизменяемый пакет результатов;",
    "article1_claim_evidence_map.json — карта доказательств;",
    "article1_validation_report.json — PASS/FAIL/BLOCKED по всем критериям;",
    "statistical_analysis_plan.md и отклонения от плана;",
    "reproduction_report.md с одной командой чистого воспроизведения;",
    "manuscript_patch/proposed_article1_patch.md и diff_report.md;",
    "figures/ с исходными векторными версиями, PNG-превью и метаданными;",
    "final_agent_report.md с кратким резюме, нерешёнными рисками и точной допустимой формулировкой главного вывода.",
):
    add_bullet(doc, item)

add_heading(doc, "13. Формат итогового ответа нейросети", 1)
add_para(doc, "В финальном сообщении агент обязан вывести только проверяемые результаты в следующем порядке:")
for item in (
    "Итоговый статус: PASS, FAIL или BLOCKED.",
    "Run ID, source commit и путь к пакету результатов.",
    "Статус каждого пункта 89–96 с одним предложением доказательства.",
    "Какие числа, рисунки и формулировки статьи изменились.",
    "Какой вывод о гистерезисе разрешён данными: наблюдение зависимости от предыстории, уменьшение или преодоление.",
    "Нерешённые ограничения и следующий минимальный эксперимент.",
):
    add_number(doc, item)

add_heading(doc, "14. Порядок исполнения", 1)
for item in (
    "P0. Найти код и происхождение данных; изолировать run_id.",
    "P0. Восстановить или повторить узкий v6; регенерировать доказательную цепочку.",
    "P1. Зафиксировать M_th и статус M; выполнить чувствительность и валидацию окон.",
    "P0. Получить per-seed v7 с sham-контролем и направленными оценками.",
    "P0. Повторить карту переходов из сформированных режимов с цензурированием.",
    "P0. Сравнить стратегии компенсации или снять сильный тезис.",
    "P2. Исключить или полностью реплицировать v5.",
    "Собрать карту доказательств, прогнать QA и подготовить proposed patch.",
):
    add_number(doc, item)

add_callout(
    doc,
    "Определение готовности.",
    "Работа завершена только тогда, когда новый исследователь может из чистого окружения одной задокументированной командой воспроизвести данные, статистику и рисунки первой статьи, а каждое оставшееся утверждение имеет подтверждённый claim_id. Наличие красивого текста без этой цепочки не считается выполнением ТЗ.",
    fill=PALE_GREEN,
    border="548235",
)

# Core properties.
doc.core_properties.title = "ТЗ для нейросетевого агента: редакторские проверки статьи 1"
doc.core_properties.subject = "Ревалидация пространства токов, переходных процессов и гистерезиса"
doc.core_properties.author = "Лаборатория нейробиоморфных технологий"
doc.core_properties.keywords = "CPG, гистерезис, переходные процессы, воспроизводимость, техническое задание"
doc.core_properties.comments = "Формулы вставлены как нативные Word/OMML уравнения."

doc.save(OUT)
print(OUT)
