"""Insert the enlarged Times New Roman figure set into the Article 1 Word file."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "Статья1_графики_EN_Springer_20261020.docx"
DEST = ROOT / "Статья1_графики_EN_TimesNewRoman_20261020.docx"
FIGURES = ROOT / "article1_springer_figures_EN_20261020"
WIDTH_IN = {4: 5.90, 7: 6.00}


def has_image(paragraph) -> bool:
    return bool(paragraph._p.xpath(".//a:blip"))


def set_times_new_roman(font_owner) -> None:
    font_owner.font.name = "Times New Roman"
    rpr = font_owner._element.get_or_add_rPr()
    fonts = rpr.rFonts
    if fonts is None:
        fonts = rpr.get_or_add_rFonts()
    for field in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn("w:" + field), "Times New Roman")


def main() -> None:
    doc = Document(SOURCE)
    for style in doc.styles:
        if style.type in (WD_STYLE_TYPE.PARAGRAPH, WD_STYLE_TYPE.CHARACTER):
            set_times_new_roman(style)
    for paragraph in doc.paragraphs:
        for run in paragraph.runs:
            set_times_new_roman(run)
    positions = [i for i, p in enumerate(doc.paragraphs) if has_image(p)]
    if len(positions) != 7:
        raise ValueError(f"Expected seven images; found {positions}")
    set_times_new_roman(doc.styles["Caption"])
    doc.styles["Caption"].font.size = Pt(10.5)
    for number, position in enumerate(positions, 1):
        image_p = doc.paragraphs[position]
        caption_p = doc.paragraphs[position + 1]
        if not caption_p.text.startswith(f"Рис. {number}."):
            raise ValueError((number, position, caption_p.text[:60]))
        for run in list(image_p.runs):
            run._element.getparent().remove(run._element)
        width = Inches(WIDTH_IN.get(number, 6.32))
        image_p.add_run().add_picture(str(FIGURES / f"Fig{number}.png"), width=width)
        image_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image_p.paragraph_format.keep_with_next = True
        for run in caption_p.runs:
            set_times_new_roman(run)
            run.font.size = Pt(10.5)
    doc.save(DEST)
    reloaded = Document(DEST)
    if len(reloaded.inline_shapes) != 7:
        raise AssertionError("Saved document must have seven embedded figures")
    print(DEST)


if __name__ == "__main__":
    main()
