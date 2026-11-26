"""Build a DOCX report from the assembled Markdown report."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


RUN_DIR = Path(__file__).resolve().parents[1]
SOURCE = RUN_DIR / "Отчет_дополнительный_анализ_статья_1.md"
OUTPUT = RUN_DIR / "Отчет_дополнительный_анализ_статья_1.docx"


def clean(text: str) -> str:
    text = text.replace("**", "").replace("`", "")
    text = text.replace(r"\(", "").replace(r"\)", "")
    text = text.replace(r"\mathrm", "")
    text = text.replace("{", "").replace("}", "")
    text = text.replace(r"\ge", "≥")
    return text


def set_cell_margins(cell, top=70, start=70, bottom=70, end=70):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def configure(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.7)
    section.bottom_margin = Cm(1.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")

    for name, size, color in (
        ("Title", 18, "000000"),
        ("Heading 1", 15, "000000"),
        ("Heading 2", 12, "1F4E79"),
    ):
        style = document.styles[name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")


def add_inline(paragraph, text: str) -> None:
    """Add a line with simple Markdown bold markers."""
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(clean(part[2:-2]))
            run.bold = True
        else:
            paragraph.add_run(clean(part))


def build() -> Path:
    document = Document()
    configure(document)

    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    after_image = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        if stripped.startswith("# "):
            p = document.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run(clean(stripped[2:]))
            continue
        if stripped.startswith("## "):
            document.add_heading(clean(stripped[3:]), level=1)
            continue

        image = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image:
            image_path = RUN_DIR / image.group(2)
            p = document.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run()
            run.add_picture(str(image_path), width=Inches(6.55))
            after_image = True
            continue

        if stripped.startswith("- "):
            p = document.add_paragraph(style="List Bullet")
            add_inline(p, stripped[2:])
            after_image = False
            continue

        p = document.add_paragraph()
        if stripped.startswith("**Рисунок"):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            p.runs
            add_inline(p, stripped)
            for run in p.runs:
                run.font.size = Pt(9)
            after_image = False
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.first_line_indent = Cm(0.7)
            p.paragraph_format.space_after = Pt(4)
            add_inline(p, stripped)
            after_image = False

    document.core_properties.title = "Дополнительный анализ для статьи 1"
    document.core_properties.subject = "CPG, диапазон токов 0–20 пА"
    document.core_properties.author = "Проект Rybak CPG"
    document.save(OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
