from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
RUN = (
    ROOT
    / "article1_additional_analysis_review"
    / "article1_additional_analysis"
    / "20260924_140904_b6e22e42d245"
)
OUT = ROOT / "article1_additional_analysis_figures_corrected"

BLACK = "#111111"
GRAY = "#7F7F7F"
LIGHT_GRAY = "#E6E6E6"
BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
VERMILLION = "#D55E00"
PURPLE = "#CC79A7"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "arialbd.ttf" if bold else "arial.ttf"
    path = Path("C:/Windows/Fonts") / name
    return ImageFont.truetype(str(path), size=size)


def centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, fnt, fill=BLACK) -> None:
    box = draw.textbbox((0, 0), text, font=fnt)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1] - (box[3] - box[1]) / 2), text, font=fnt, fill=fill)


def rotated_label(image: Image.Image, xy: tuple[int, int], text: str, fnt, fill=BLACK) -> None:
    box = fnt.getbbox(text)
    layer = Image.new("RGBA", (box[2] - box[0] + 30, box[3] - box[1] + 30), (255, 255, 255, 0))
    layer_draw = ImageDraw.Draw(layer)
    layer_draw.text((15 - box[0], 15 - box[1]), text, font=fnt, fill=fill)
    layer = layer.rotate(90, expand=True, resample=Image.Resampling.BICUBIC)
    image.alpha_composite(layer, (int(xy[0] - layer.width / 2), int(xy[1] - layer.height / 2)))


class Axes:
    def __init__(
        self,
        image: Image.Image,
        box: tuple[int, int, int, int],
        xlim: tuple[float, float],
        ylim: tuple[float, float],
    ) -> None:
        self.image = image
        self.draw = ImageDraw.Draw(image)
        self.left, self.top, self.right, self.bottom = box
        self.xlim = xlim
        self.ylim = ylim

    def x(self, value: float) -> float:
        return self.left + (value - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * (self.right - self.left)

    def y(self, value: float) -> float:
        return self.bottom - (value - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.bottom - self.top)

    def frame(self, xticks: list[float], yticks: list[float], xlabel: str, ylabel: str) -> None:
        d = self.draw
        d.line((self.left, self.top, self.left, self.bottom), fill=BLACK, width=6)
        d.line((self.left, self.bottom, self.right, self.bottom), fill=BLACK, width=6)
        tick_font = font(43)
        label_font = font(54)
        for value in xticks:
            xx = self.x(value)
            d.line((xx, self.bottom, xx, self.bottom + 18), fill=BLACK, width=5)
            centered(d, (xx, self.bottom + 55), f"{value:g}", tick_font)
        for value in yticks:
            yy = self.y(value)
            d.line((self.left - 18, yy, self.left, yy), fill=BLACK, width=5)
            if abs(value) < 2 and value != int(value):
                text = f"{value:.2f}".rstrip("0").rstrip(".")
            else:
                text = f"{value:g}"
            box = d.textbbox((0, 0), text, font=tick_font)
            d.text((self.left - 30 - (box[2] - box[0]), yy - (box[3] - box[1]) / 2), text, font=tick_font, fill=BLACK)
        centered(d, ((self.left + self.right) / 2, self.bottom + 125), xlabel, label_font)
        rotated_label(self.image, (self.left - 135, (self.top + self.bottom) // 2), ylabel, label_font)

    def point(self, x: float, y: float, radius: int, fill: str, outline: str | None = None, width: int = 3) -> None:
        xx, yy = self.x(x), self.y(y)
        self.draw.ellipse((xx - radius, yy - radius, xx + radius, yy + radius), fill=fill, outline=outline, width=width)

    def line(self, points: list[tuple[float, float]], fill: str, width: int = 6) -> None:
        self.draw.line([(self.x(x), self.y(y)) for x, y in points], fill=fill, width=width, joint="curve")


def panel_label(draw: ImageDraw.ImageDraw, x: int, y: int, label: str) -> None:
    draw.text((x, y), label, font=font(84, bold=True), fill=BLACK)


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def heat_color(value: float) -> str:
    stops = [(0.0, (8, 48, 107)), (0.5, (42, 158, 143)), (1.0, (240, 196, 25))]
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        if value <= b:
            t = (value - a) / (b - a)
            rgb = tuple(round(ca[i] + t * (cb[i] - ca[i])) for i in range(3))
            return "#%02X%02X%02X" % rgb
    return "#F0C419"


def make_fig3() -> Path:
    pairs = pd.read_csv(RUN / "processed" / "reachability_pairs.csv")
    rest = pd.read_csv(RUN / "processed" / "reachability_from_rest.csv")
    width, height = 4276, 1780
    image = Image.new("RGBA", (width, height), "white")
    draw = ImageDraw.Draw(image)
    panel_label(draw, 80, 40, "A")
    panel_label(draw, 1600, 40, "B")
    panel_label(draw, 3050, 40, "C")

    levels = [8, 12, 14, 16, 19]
    left, top, cell = 250, 300, 220
    label_font = font(45)
    value_font = font(38, bold=True)
    small_font = font(31)
    for row, start in enumerate(reversed(levels)):
        for col, end in enumerate(levels):
            x0, y0 = left + col * cell, top + row * cell
            if start == end:
                fill, text, text_fill = "#FFFFFF", "—", GRAY
            else:
                group = pairs[(pairs["i_start"] == start) & (pairs["i_end"] == end)]
                eligible = group[group["precondition_pass"] == 1]
                n = len(eligible)
                if n == 0:
                    fill, text, text_fill = LIGHT_GRAY, "n=0", "#666666"
                else:
                    successes = int(eligible["success"].sum())
                    rate = successes / n
                    fill = heat_color(rate)
                    text = f"{successes}/{n}"
                    text_fill = "white" if rate < 0.42 else BLACK
            draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=fill, outline="white", width=5)
            centered(draw, (x0 + cell / 2, y0 + cell / 2), text, value_font if "/" in text else small_font, text_fill)
    for col, value in enumerate(levels):
        centered(draw, (left + (col + 0.5) * cell, top + 5 * cell + 55), str(value), label_font)
    for row, value in enumerate(reversed(levels)):
        box = draw.textbbox((0, 0), str(value), font=label_font)
        draw.text((left - 35 - (box[2] - box[0]), top + (row + 0.5) * cell - 25), str(value), font=label_font, fill=BLACK)
    centered(draw, (left + 2.5 * cell, top + 5 * cell + 130), "I target (pA)", font(54))
    rotated_label(image, (left - 130, top + int(2.5 * cell)), "I start (pA)", font(54))
    centered(draw, (left + 2.5 * cell, top - 55), "Eligible starts only", font(40, bold=True))

    ax_b = Axes(image, (1770, 260, 2820, 1460), (5.2, 20.8), (0.0, 10.4))
    ax_b.frame([6, 10, 14, 18], [0, 2, 4, 6, 8, 10], "I target (pA)", "Time to threshold (s)")
    rng = np.random.default_rng(20260924)
    for target, group in rest.groupby("i_end"):
        event_times = []
        for _, row in group.iterrows():
            jitter = float(rng.uniform(-0.16, 0.16))
            if int(row["censored"]) == 1:
                ax_b.point(float(target) + jitter, float(row["T_settle_ms"]) / 1000.0, 12, "white", GRAY, 5)
            else:
                value = float(row["T_settle_ms"]) / 1000.0
                event_times.append(value)
                ax_b.point(float(target) + jitter, value, 13, SKY, BLUE, 3)
        if event_times:
            median = float(np.median(event_times))
            ax_b.line([(float(target) - 0.36, median), (float(target) + 0.36, median)], BLACK, 7)
    draw.ellipse((1850, 185, 1876, 211), fill=SKY, outline=BLUE, width=3)
    draw.text((1890, 168), "event", font=font(33), fill=BLACK)
    draw.ellipse((2100, 185, 2126, 211), fill="white", outline=GRAY, width=5)
    draw.text((2140, 168), "censored", font=font(33), fill=BLACK)

    summary = rest.groupby("i_end")["success"].agg(["sum", "count"]).reset_index()
    ax_c = Axes(image, (3220, 260, 4110, 1460), (5.2, 20.8), (0.0, 1.05))
    ax_c.frame([6, 10, 14, 18], [0, 0.25, 0.5, 0.75, 1.0], "I target (pA)", "Success fraction")
    ax_c.draw.line((ax_c.left, ax_c.y(0.5), ax_c.right, ax_c.y(0.5)), fill="#444444", width=4)
    points = []
    for _, row in summary.iterrows():
        target = float(row["i_end"])
        successes, total = int(row["sum"]), int(row["count"])
        rate = successes / total
        low, high = wilson(successes, total)
        xx = ax_c.x(target)
        ax_c.draw.line((xx, ax_c.y(low), xx, ax_c.y(high)), fill=BLUE, width=6)
        ax_c.draw.line((xx - 12, ax_c.y(low), xx + 12, ax_c.y(low)), fill=BLUE, width=5)
        ax_c.draw.line((xx - 12, ax_c.y(high), xx + 12, ax_c.y(high)), fill=BLUE, width=5)
        ax_c.point(target, rate, 16, BLUE)
        centered(draw, (xx, ax_c.y(rate) - 45), f"{successes}/{total}", font(27), BLACK)
        points.append((target, rate))
    ax_c.line(points, BLUE, 7)

    out = OUT / "fig3_dynamic_reachability_corrected.png"
    OUT.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(out, dpi=(600, 600), optimize=True)
    return out


def make_fig5() -> Path:
    onset = pd.read_csv(RUN / "processed" / "stability_onset.csv")
    seeded = pd.read_csv(RUN / "processed" / "stability_basin.csv")
    perturb = pd.read_csv(RUN / "processed" / "stability_perturb.csv")
    l2 = pd.read_csv(RUN / "figure_source_data" / "fig5D_boundaries.csv")
    rest_summary = pd.read_csv(RUN / "processed" / "reachability_from_rest_summary.csv")

    width, height = 4276, 3375
    image = Image.new("RGBA", (width, height), "white")
    draw = ImageDraw.Draw(image)
    boxes = {
        "A": (300, 230, 1900, 1450),
        "B": (2500, 230, 4070, 1450),
        "C": (300, 1930, 1900, 3100),
        "D": (2500, 1930, 4070, 3100),
    }
    for label, (left, top, _, _) in boxes.items():
        panel_label(draw, left - 220, top - 190, label)

    ax_a = Axes(image, boxes["A"], (-0.8, 20.8), (0.0, 1.05))
    ax_a.frame([0, 5, 10, 15, 20], [0, 0.25, 0.5, 0.75, 1.0], "I symmetric (pA)", "M (HistGB score)")
    ax_a.draw.line((ax_a.left, ax_a.y(0.7), ax_a.right, ax_a.y(0.7)), fill="#333333", width=4)
    rng = np.random.default_rng(4)
    for _, row in onset.iterrows():
        ax_a.point(float(row["i_stim"]) + float(rng.uniform(-0.12, 0.12)), float(row["M"]), 10, SKY)
    onset_mean = onset.groupby("i_stim")["M"].mean().reset_index()
    ax_a.line([(float(r.i_stim), float(r.M)) for r in onset_mean.itertuples()], BLUE, 8)
    for row in onset_mean.itertuples():
        ax_a.point(float(row.i_stim), float(row.M), 15, BLUE)
    draw.text((ax_a.right - 240, ax_a.top + 20), "n=6/I", font=font(34), fill=BLACK)

    seeded_summary = seeded.groupby("i_stim")["in_basin"].agg(["sum", "count"]).reset_index()
    ax_b = Axes(image, boxes["B"], (5.0, 20.2), (-0.08, 1.12))
    ax_b.frame([6, 10, 14, 18], [0, 0.25, 0.5, 0.75, 1.0], "I symmetric (pA)", "Fraction M ≥ 0.70")
    points = []
    for _, row in seeded_summary.iterrows():
        current = float(row["i_stim"])
        successes, total = int(row["sum"]), int(row["count"])
        rate = successes / total
        low, high = wilson(successes, total)
        xx = ax_b.x(current)
        ax_b.draw.line((xx, ax_b.y(low), xx, ax_b.y(high)), fill=GREEN, width=6)
        ax_b.draw.line((xx - 12, ax_b.y(low), xx + 12, ax_b.y(low)), fill=GREEN, width=5)
        ax_b.draw.line((xx - 12, ax_b.y(high), xx + 12, ax_b.y(high)), fill=GREEN, width=5)
        ax_b.point(current, rate, 15, GREEN)
        points.append((current, rate))
    ax_b.line(points, GREEN, 8)
    diagonal = l2[np.isclose(l2["i_flex"], l2["i_ext"], atol=0.26)].sort_values("i_flex")
    for row in diagonal.itertuples():
        y = 1.055 if int(row.M_ge_070) else -0.035
        xx, yy = ax_b.x(float(row.i_flex)), ax_b.y(y)
        ax_b.draw.rectangle((xx - 9, yy - 9, xx + 9, yy + 9), fill=ORANGE)
    draw.rectangle((ax_b.right - 440, ax_b.top + 40, ax_b.right - 415, ax_b.top + 65), fill=ORANGE)
    draw.text((ax_b.right - 395, ax_b.top + 23), "static L2", font=font(32), fill=BLACK)
    draw.text((ax_b.right - 310, ax_b.bottom - 70), "n=25/I", font=font(32), fill=BLACK)

    eligible = perturb[perturb["pre_established"] == 1].copy()
    ax_c = Axes(image, boxes["C"], (-5.2, 5.2), (0.0, 6.3))
    ax_c.frame([-4, 4], [0, 1, 2, 3, 4, 5, 6], "Current pulse (pA)", "Time after pulse (s)")
    rng = np.random.default_rng(5)
    for kick, group in eligible.groupby("kick_pA"):
        for _, row in group.iterrows():
            x = float(kick) + float(rng.uniform(-0.28, 0.28))
            y = float(row["T_return_ms"]) / 1000.0
            if int(row["returned"]) == 1:
                ax_c.point(x, y, 16, SKY, BLUE, 3)
            else:
                ax_c.point(x, y, 16, "white", GRAY, 5)
        successes = int(group["returned"].sum())
        centered(draw, (ax_c.x(float(kick)), ax_c.top - 55), f"{successes}/{len(group)} returned", font(32, bold=True))
    draw.text((ax_c.left + 500, ax_c.top - 55), "Eligible starts only", font=font(31), fill="#555555")
    legend_y = ax_c.bottom - 115
    draw.ellipse((ax_c.left + 30, legend_y, ax_c.left + 60, legend_y + 30), fill=SKY, outline=BLUE, width=3)
    draw.text((ax_c.left + 75, legend_y - 13), "returned", font=font(32), fill=BLACK)
    draw.ellipse((ax_c.left + 310, legend_y, ax_c.left + 340, legend_y + 30), fill="white", outline=GRAY, width=5)
    draw.text((ax_c.left + 355, legend_y - 13), "censored", font=font(32), fill=BLACK)

    ax_d = Axes(image, boxes["D"], (0.0, 20.0), (0.0, 20.0))
    ax_d.frame([0, 5, 10, 15, 20], [0, 5, 10, 15, 20], "I flex (pA)", "I ext (pA)")
    for row in l2.itertuples():
        color = GREEN if int(row.M_ge_070) else "#D4D4D4"
        ax_d.point(float(row.i_flex), float(row.i_ext), 7, color)
    ax_d.point(6.5, 6.5, 22, "white", ORANGE, 9)
    ax_d.point(10.0, 10.0, 22, "white", PURPLE, 9)
    reachable = rest_summary[rest_summary["success_rate"] >= 0.5]
    for row in reachable.itertuples():
        ax_d.point(float(row.i_end), float(row.i_end), 25, "white", BLUE, 10)
    legend_x, legend_y = ax_d.left + 40, ax_d.bottom - 255
    draw.ellipse((legend_x, legend_y, legend_x + 36, legend_y + 36), fill="white", outline=ORANGE, width=8)
    draw.text((legend_x + 55, legend_y - 8), "static first crossing", font=font(31), fill=BLACK)
    draw.ellipse((legend_x, legend_y + 65, legend_x + 36, legend_y + 101), fill="white", outline=PURPLE, width=8)
    draw.text((legend_x + 55, legend_y + 57), "seeded fraction ≥ 0.5", font=font(31), fill=BLACK)
    draw.ellipse((legend_x, legend_y + 130, legend_x + 36, legend_y + 166), fill="white", outline=BLUE, width=8)
    draw.text((legend_x + 55, legend_y + 122), "from-rest success ≥ 0.5", font=font(31), fill=BLACK)

    out = OUT / "fig5_operational_boundaries_corrected.png"
    OUT.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(out, dpi=(600, 600), optimize=True)
    return out


if __name__ == "__main__":
    print(make_fig3())
    print(make_fig5())
