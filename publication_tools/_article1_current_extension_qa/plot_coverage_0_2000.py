"""Show measured muscle-output current points without extrapolation."""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from build_article import read_confirm_runs, summarize, valid_numbers, working


MAX_CURRENT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
if MAX_CURRENT not in (200, 2000):
    raise ValueError("Use 200 or 2000 as the current-range limit")
OUT = Path(__file__).with_name(f"coverage_and_existing_heatmaps_0_{MAX_CURRENT}.png")
ARIAL = r"C:\Windows\Fonts\arial.ttf"
ARIAL_BOLD = r"C:\Windows\Fonts\arialbd.ttf"


def f(size, bold=False):
    return ImageFont.truetype(ARIAL_BOLD if bold else ARIAL, size)


def blend(a, b, t):
    t = max(0.0, min(1.0, t))
    aa = tuple(int(a[i : i + 2], 16) for i in (1, 3, 5))
    bb = tuple(int(b[i : i + 2], 16) for i in (1, 3, 5))
    return tuple(round(x + (y - x) * t) for x, y in zip(aa, bb))


def text_center(draw, x, y, label, face, fill):
    box = draw.textbbox((0, 0), label, font=face)
    draw.text((x - (box[2] - box[0]) / 2, y), label, font=face, fill=fill)


def axes(draw, rect, maximum, ticks):
    x0, y0, x1, y1 = rect
    for t in ticks:
        x = x0 + t / maximum * (x1 - x0)
        y = y1 - t / maximum * (y1 - y0)
        draw.line((x, y0, x, y1), fill="#dfe6eb", width=2)
        draw.line((x0, y, x1, y), fill="#dfe6eb", width=2)
        text_center(draw, x, y1 + 13, str(t), f(27), "#607080")
        label = str(t)
        box = draw.textbbox((0, 0), label, font=f(27))
        draw.text((x0 - 19 - box[2], y - 15), label, font=f(27), fill="#607080")
    draw.line((x0, y0, x0, y1, x1, y1), fill="#1d2b38", width=4)
    return (
        lambda val: x0 + val / maximum * (x1 - x0),
        lambda val: y1 - val / maximum * (y1 - y0),
    )


def main():
    points = summarize(read_confirm_runs())
    image = Image.new("RGB", (3100, 1280), "white")
    d = ImageDraw.Draw(image)
    d.text((70, 22), f"Покрытие и предварительные показатели для диапазона 0–{MAX_CURRENT}", font=f(49, True), fill="#1d2b38")
    d.text((70, 88), "443 пары из архива · 60 реализаций/пару · численная сходимость проверена не для всех", font=f(34), fill="#607080")

    panels = [
        (f"Обзор 0–{MAX_CURRENT}: покрытие", (130, 235, 900, 1005), MAX_CURRENT),
        ("Увеличение: рабочий выход", (1190, 235, 1960, 1005), 60),
        ("Увеличение: PLV", (2245, 235, 3015, 1005), 60),
    ]
    for name, rect, maximum in panels:
        d.text((rect[0] - 15, 170), name, font=f(36, True), fill="#1d2b38")
        ticks = (0, 500, 1000, 1500, 2000) if maximum == 2000 else (0, 50, 100, 150, 200) if maximum == 200 else (0, 20, 40, 60)
        xx, yy = axes(d, rect, maximum, ticks)
        text_center(d, (rect[0] + rect[2]) / 2, 1070, "Iсг, ед. модели", f(32), "#1d2b38")
        d.text((rect[0] - 8, 1120), "Iразг по вертикали, ед. модели", font=f(27), fill="#607080")

        if maximum != 60:
            if maximum == 200:
                # Draw only actual sampled coordinates; leave the rest white.
                for (j, delta), item in points.items():
                    i_flex, i_ext = j + delta / 2, j - delta / 2
                    v = item["k_joint"] / 60
                    x, y = xx(i_flex), yy(i_ext)
                    d.ellipse((x - 2, y - 2, x + 2, y + 2), fill=blend("#e5edf1", "#087f8c", v))
            # This is an outline of the sampled envelope, not a filled result cell.
            x60, y60 = xx(60), yy(60)
            d.rectangle((rect[0], y60, x60, rect[3]), outline="#087f8c", width=5)
            d.line((x60 + 10, y60, x60 + 115, y60 - 105), fill="#087f8c", width=4)
            d.text((x60 + 125, y60 - 125), "измеренные точки", font=f(29), fill="#087f8c")
            d.text((x60 + 125, y60 - 86), "только внутри ~0–60", font=f(29), fill="#087f8c")
            continue

        vals = []
        for (j, delta), item in points.items():
            i_flex, i_ext = j + delta / 2, j - delta / 2
            if name.endswith("PLV"):
                arr = valid_numbers(item["rows"], "plv", lambda r: working(r, "phase_valid"))
                v = statistics.median(arr) if arr else None
            else:
                v = item["k_joint"] / 60
            vals.append((v, i_flex, i_ext))
        for v, i_flex, i_ext in sorted(vals, key=lambda x: -1 if x[0] is None else x[0]):
            x, y = xx(i_flex), yy(i_ext)
            if v is None:
                d.line((x - 4, y - 4, x + 4, y + 4), fill="#7b8996", width=2)
                d.line((x - 4, y + 4, x + 4, y - 4), fill="#7b8996", width=2)
            else:
                color = blend("#e5edf1", "#087f8c" if name.endswith("выход") else "#2d5e9c", v)
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)

    d.text((1190, 1175), "Цвет: от 0 (светлый) до 1 (тёмный); белое поле — не исследовано", font=f(31), fill="#1d2b38")
    d.text((1190, 1220), "Показатели предварительные; численно неустойчивые пары требуют пересчёта", font=f(26), fill="#607080")
    image.save(OUT, dpi=(300, 300), optimize=True)
    print(OUT)


if __name__ == "__main__":
    main()
