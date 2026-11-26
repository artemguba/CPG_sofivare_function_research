"""Render a supplemental phase/PLV validation figure from the 2026-10-05 ZIP.

Only raw/map_runs.csv and raw/hysteresis_staircase_levels.csv are read.
Requires Pillow, not matplotlib. Usage:

    python make_article1_literature_method_checks.py --zip path/to/source.zip

The bootstrap resamples the 40 paired noise-seed trajectories within each
hold duration. Its intervals are pointwise percentile intervals, not a
simultaneous band or an equivalence test.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import random
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin


DEFAULT_ZIP = Path(
    r"C:\Users\vvguba\Downloads\Telegram Desktop\20261005_222327_b6e22e42d245.zip"
)
DEFAULT_OUTPUT = Path(__file__).with_name("article1_literature_method_checks_20261006.png")
SIZE = (3000, 1800)  # 10 × 6 in at 300 dpi
BLUE = (0, 114, 178)
ORANGE = (213, 94, 0)
PURPLE = (100, 75, 157)
TEAL = (0, 143, 108)
MAGENTA = (173, 73, 139)
INK = (37, 48, 61)
MID = (101, 112, 123)
GRID = (223, 229, 235)
FONT_PATH = Path(r"C:\Windows\Fonts\arial.ttf")
BOLD_PATH = Path(r"C:\Windows\Fonts\arialbd.ttf")


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = BOLD_PATH if bold else FONT_PATH
    return ImageFont.truetype(str(path), size)


def read_csv_member(zf: ZipFile, basename: str) -> list[dict[str, str]]:
    matches = [n for n in zf.namelist() if n.endswith("/raw/" + basename)]
    if len(matches) != 1:
        raise ValueError(f"Expected one raw/{basename}, found {len(matches)}")
    with zf.open(matches[0]) as raw:
        return list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))


def finite_cell(row: dict[str, str], key: str) -> float | None:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        raise ValueError("Cannot take a percentile of an empty group")
    index = (len(sorted_values) - 1) * p
    lo = int(math.floor(index))
    hi = int(math.ceil(index))
    return sorted_values[lo] + (index - lo) * (sorted_values[hi] - sorted_values[lo])


def phase_bins(
    rows: list[dict[str, str]],
) -> tuple[dict[str, list[tuple[float, float, float, float]]], dict[str, int], dict[str, int], int]:
    bins: dict[str, list[list[float]]] = {
        "high": [[] for _ in range(18)],
        "low": [[] for _ in range(18)],
    }
    counts = {"high": 0, "low": 0}
    disagreements = {"high": 0, "low": 0}
    for row in rows:
        hilbert = finite_cell(row, "phase_error_deg")
        peaks = finite_cell(row, "phase_error_peaks_deg")
        plv = finite_cell(row, "plv")
        if hilbert is None or peaks is None or plv is None:
            continue
        if not (0 <= hilbert <= 180 and 0 <= peaks <= 180):
            continue
        label = "high" if plv >= 0.70 else "low"
        bins[label][min(int(hilbert // 10), 17)].append(peaks)
        counts[label] += 1
        disagreements[label] += int(row["hilbert_peak_angle_disagree"])
    result = {"high": [], "low": []}
    for label in ("high", "low"):
        for i, group in enumerate(bins[label]):
            group.sort()
            # Suppress unstable quantiles from sparsely occupied bins.
            if len(group) < 30:
                continue
            result[label].append(
                (i * 10 + 5, percentile(group, 0.10), percentile(group, 0.50), percentile(group, 0.90))
            )
    changes = sum(
        row.get("muscle_working") != row.get("muscle_working_peaks")
        for row in rows
    )
    return result, counts, disagreements, changes


def paired_plv(
    rows: list[dict[str, str]], bootstrap_reps: int
) -> tuple[list[float], dict[int, dict[float, dict[str, tuple[float, float, float]]]], dict[int, dict[float, int]]]:
    # One value per hold × branch × current × seed. The same sampled seed
    # indices are used for up, down and their paired difference.
    values: dict[int, dict[str, dict[float, dict[int, float]]]] = {
        5000: {"up": {}, "down": {}},
        15000: {"up": {}, "down": {}},
    }
    for row in rows:
        if row.get("protocol") != "up_down" or row.get("branch") not in ("up", "down"):
            continue
        hold, current, plv, seed = (
            finite_cell(row, "hold_ms"),
            finite_cell(row, "I_pA"),
            finite_cell(row, "plv"),
            finite_cell(row, "noise_seed"),
        )
        if None in (hold, current, plv, seed):
            continue
        hold_i = int(round(hold))
        if hold_i not in values:
            continue
        branch = row["branch"]
        cell = values[hold_i][branch].setdefault(current, {})
        seed_i = int(seed)
        if seed_i in cell:
            raise ValueError(f"Duplicate seed {seed_i}: {hold_i}, {branch}, {current}")
        cell[seed_i] = plv

    currents = sorted(
        set.intersection(*(set(values[h][b]) for h in values for b in ("up", "down")))
    )
    # The terminal 9 pA level lacks a down measurement. All plotted currents
    # therefore have both directions at both hold durations.
    if len(currents) != 20:
        raise ValueError(f"Expected 20 shared currents, got {len(currents)}")

    result: dict[int, dict[float, dict[str, tuple[float, float, float]]]] = {}
    seed_counts: dict[int, dict[float, int]] = {}
    for hold in (5000, 15000):
        rng = random.Random(20261006 + hold)
        result[hold] = {}
        seed_counts[hold] = {}
        for current in currents:
            # At 4 pA / 5 s, two up-branch PLVs are undefined. Keep all
            # currents and resample the 38 complete pairs at that point.
            seed_ids = sorted(set(values[hold]["up"][current]) & set(values[hold]["down"][current]))
            n = len(seed_ids)
            if not 38 <= n <= 40:
                raise ValueError(f"Unexpected paired PLV count {n} at {hold} ms, {current} pA")
            seed_counts[hold][current] = n
            up_vals = [values[hold]["up"][current][seed] for seed in seed_ids]
            down_vals = [values[hold]["down"][current][seed] for seed in seed_ids]
            draws = {"up": [], "down": [], "delta": []}
            for _ in range(bootstrap_reps):
                indices = [rng.randrange(n) for _ in range(n)]
                up = mean(up_vals[i] for i in indices)
                down = mean(down_vals[i] for i in indices)
                draws["up"].append(up)
                draws["down"].append(down)
                draws["delta"].append(down - up)
            estimates = {
                "up": mean(up_vals),
                "down": mean(down_vals),
                "delta": mean(d - u for u, d in zip(up_vals, down_vals)),
            }
            result[hold][current] = {}
            for name in ("up", "down", "delta"):
                distribution = sorted(draws[name])
                result[hold][current][name] = (
                    estimates[name],
                    percentile(distribution, 0.025),
                    percentile(distribution, 0.975),
                )
    return currents, result, seed_counts


def pt(rect: tuple[int, int, int, int], x: float, y: float, xlim: tuple[float, float], ylim: tuple[float, float]) -> tuple[int, int]:
    left, top, right, bottom = rect
    px = left + (x - xlim[0]) / (xlim[1] - xlim[0]) * (right - left)
    py = bottom - (y - ylim[0]) / (ylim[1] - ylim[0]) * (bottom - top)
    return round(px), round(py)


def dashed(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: tuple[int, ...], width: int = 3, dash: int = 16, gap: int = 12) -> None:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length == 0:
        return
    u = 0.0
    while u < length:
        v = min(length, u + dash)
        draw.line(
            (
                (start[0] + dx * u / length, start[1] + dy * u / length),
                (start[0] + dx * v / length, start[1] + dy * v / length),
            ),
            fill=color,
            width=width,
        )
        u = v + gap


def axes(
    draw: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xticks: list[float],
    yticks: list[float],
    xlabels: bool = True,
    ylabels: bool = True,
) -> None:
    left, top, right, bottom = rect
    tick_font = font(37)
    for value in xticks:
        x, _ = pt(rect, value, ylim[0], xlim, ylim)
        draw.line((x, top, x, bottom), fill=GRID, width=2)
        draw.line((x, bottom, x, bottom + 11), fill=INK, width=3)
        if xlabels:
            draw.text((x, bottom + 26), f"{value:g}", font=tick_font, fill=INK, anchor="mt")
    for value in yticks:
        _, y = pt(rect, xlim[0], value, xlim, ylim)
        draw.line((left, y, right, y), fill=GRID, width=2)
        draw.line((left - 11, y, left, y), fill=INK, width=3)
        if ylabels:
            label = f"{value:g}"
            draw.text((left - 21, y), label, font=tick_font, fill=INK, anchor="rm")
    draw.rectangle(rect, outline=INK, width=3)


def vertical_label(image: Image.Image, text: str, center: tuple[int, int], size: int = 40) -> None:
    label_font = font(size)
    b = ImageDraw.Draw(image).textbbox((0, 0), text, font=label_font)
    layer = Image.new("RGBA", (b[2] - b[0] + 14, b[3] - b[1] + 14), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((7 - b[0], 7 - b[1]), text, font=label_font, fill=INK)
    rotated = layer.rotate(90, expand=True, resample=Image.Resampling.BICUBIC)
    image.alpha_composite(rotated, (round(center[0] - rotated.width / 2), round(center[1] - rotated.height / 2)))


def ribbon(
    image: Image.Image,
    rect: tuple[int, int, int, int],
    triples: list[tuple[float, float, float, float]],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    color: tuple[int, int, int],
    alpha: int,
) -> None:
    upper = [pt(rect, x, hi, xlim, ylim) for x, _, _, hi in triples]
    lower = [pt(rect, x, lo, xlim, ylim) for x, lo, _, _ in reversed(triples)]
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(upper + lower, fill=(*color, alpha))
    image.alpha_composite(layer)


def render(
    phase: dict[str, list[tuple[float, float, float, float]]],
    phase_counts: dict[str, int],
    disagreements: dict[str, int],
    changes: int,
    map_n: int,
    currents: list[float],
    plv: dict[int, dict[float, dict[str, tuple[float, float, float]]]],
    seed_counts: dict[int, dict[float, int]],
) -> Image.Image:
    image = Image.new("RGBA", SIZE, (255, 255, 255, 255))
    d = ImageDraw.Draw(image)
    d.text((125, 68), "A", font=font(69, bold=True), fill=INK)
    d.text((230, 83), "Hilbert and peak phase estimates", font=font(49, bold=True), fill=INK)
    d.text((1390, 68), "B", font=font(69, bold=True), fill=INK)
    d.text((1495, 83), "Phase locking during the current staircase", font=font(49, bold=True), fill=INK)

    phase_rect = (250, 275, 1120, 1145)
    phase_xlim = phase_ylim = (0.0, 180.0)
    axes(d, phase_rect, phase_xlim, phase_ylim, [0, 30, 60, 90, 120, 150, 180], [0, 30, 60, 90, 120, 150, 180])
    for label, color in (("low", MAGENTA), ("high", TEAL)):
        ribbon(image, phase_rect, phase[label], phase_xlim, phase_ylim, color, 50)
    d = ImageDraw.Draw(image)
    dashed(d, pt(phase_rect, 0, 0, phase_xlim, phase_ylim), pt(phase_rect, 180, 180, phase_xlim, phase_ylim), MID, 4)
    for label, color in (("low", MAGENTA), ("high", TEAL)):
        med = [pt(phase_rect, x, m, phase_xlim, phase_ylim) for x, _, m, _ in phase[label]]
        d.line(med, fill=color, width=8, joint="curve")
        for x, y in med:
            if label == "high":
                d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)
            else:
                d.rectangle((x - 7, y - 7, x + 7, y + 7), fill=color)
    d.text((685, 1219), "Hilbert anti-phase error (°)", font=font(43), fill=INK, anchor="mt")
    vertical_label(image, "Peak anti-phase error (°)", (85, 708), 43)
    d = ImageDraw.Draw(image)
    d.line((305, 1350, 375, 1350), fill=TEAL, width=8)
    d.ellipse((334, 1343, 348, 1357), fill=TEAL)
    d.text((395, 1350), "PLV ≥ 0.70", font=font(38), fill=INK, anchor="lm")
    d.line((670, 1350, 740, 1350), fill=MAGENTA, width=8)
    d.rectangle((699, 1343, 713, 1357), fill=MAGENTA)
    d.text((760, 1350), "PLV < 0.70", font=font(38), fill=INK, anchor="lm")
    dashed(d, (305, 1407), (375, 1407), MID, width=4)
    d.text((395, 1407), "Identity", font=font(36), fill=INK, anchor="lm")
    d.text((668, 1407), "Median and 10th–90th percentile", font=font(34), fill=INK, anchor="lm")
    d.text((255, 1490), f"High PLV: {phase_counts['high']:,} pairs; >35° disagreement: {disagreements['high']:,}".replace(",", " "), font=font(35), fill=MID)
    d.text((255, 1540), f"Low PLV: {phase_counts['low']:,} pairs; >35° disagreement: {disagreements['low']:,}".replace(",", " "), font=font(35), fill=MID)
    d.text((255, 1590), f"Binary labels changed: {changes:,}/{map_n:,}".replace(",", " "), font=font(35), fill=MID)

    # Two matched subpanels keep up/down PLV and their paired difference
    # visible for each hold duration. All bands are pointwise 95% CIs.
    b_rects = {5000: ((1490, 300, 2095, 900), (1490, 1100, 2095, 1400)),
               15000: ((2290, 300, 2895, 900), (2290, 1100, 2895, 1400))}
    xlim = (4.0, 8.75)
    max_delta = max(abs(bound) for hold in (5000, 15000) for c in currents
                    for bound in plv[hold][c]["delta"][1:])
    delta_limit = max(0.15, math.ceil(max_delta / 0.05) * 0.05)
    dylim = (-delta_limit, delta_limit)
    for hold in (5000, 15000):
        top_rect, diff_rect = b_rects[hold]
        cx = (top_rect[0] + top_rect[2]) // 2
        d.text((cx, 222), f"{hold // 1000} s hold", font=font(45, bold=True), fill=INK, anchor="mm")
        axes(d, top_rect, xlim, (0, 1), [4, 5, 6, 7, 8], [0, 0.25, 0.5, 0.75, 1], xlabels=False)
        for branch, color in (("up", BLUE), ("down", ORANGE)):
            series = [(c, plv[hold][c][branch][1], plv[hold][c][branch][0], plv[hold][c][branch][2]) for c in currents]
            ribbon(image, top_rect, series, xlim, (0, 1), color, 47)
        d = ImageDraw.Draw(image)
        for branch, color in (("up", BLUE), ("down", ORANGE)):
            points = [pt(top_rect, c, plv[hold][c][branch][0], xlim, (0, 1)) for c in currents]
            d.line(points, fill=color, width=7, joint="curve")
            for x, y in points:
                if branch == "up":
                    d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
                else:
                    d.rectangle((x - 6, y - 6, x + 6, y + 6), fill=color)
        axes(d, diff_rect, xlim, dylim, [4, 5, 6, 7, 8], [-delta_limit, 0, delta_limit])
        dashed(d, pt(diff_rect, xlim[0], 0, xlim, dylim), pt(diff_rect, xlim[1], 0, xlim, dylim), MID, 3, 10, 8)
        series = [(c, plv[hold][c]["delta"][1], plv[hold][c]["delta"][0], plv[hold][c]["delta"][2]) for c in currents]
        ribbon(image, diff_rect, series, xlim, dylim, PURPLE, 68)
        d = ImageDraw.Draw(image)
        points = [pt(diff_rect, c, plv[hold][c]["delta"][0], xlim, dylim) for c in currents]
        d.line(points, fill=PURPLE, width=6, joint="curve")
        d.text((cx, 1472), "Current (pA)", font=font(43), fill=INK, anchor="mt")
    vertical_label(image, "PLV", (1350, 610), 42)
    vertical_label(image, "Down − up PLV", (1342, 1250), 39)
    d = ImageDraw.Draw(image)
    d.line((1570, 1570, 1630, 1570), fill=BLUE, width=8)
    d.ellipse((1594, 1564, 1606, 1576), fill=BLUE)
    d.text((1650, 1570), "Up", font=font(39), fill=INK, anchor="lm")
    d.line((1760, 1570, 1820, 1570), fill=ORANGE, width=8)
    d.rectangle((1784, 1564, 1796, 1576), fill=ORANGE)
    d.text((1840, 1570), "Down", font=font(39), fill=INK, anchor="lm")
    d.line((2020, 1570, 2080, 1570), fill=PURPLE, width=8)
    d.text((2100, 1570), "Down − up", font=font(39), fill=INK, anchor="lm")
    counts = sorted(set(n for hold in seed_counts.values() for n in hold.values()))
    note = ("40 paired seeds per point, except 4 pA / 5 s: n = 38"
            if counts == [38, 40] else f"Paired seeds per point: {counts}")
    d.text((1490, 1640), "Means and pointwise 95% seed-bootstrap CIs", font=font(37), fill=MID)
    d.text((1490, 1692), note, font=font(34), fill=MID)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP, help="Source ZIP containing the two raw CSV files")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output PNG path")
    parser.add_argument("--bootstrap-reps", type=int, default=2500, help="Paired seed-bootstrap replicates")
    args = parser.parse_args()
    if args.bootstrap_reps < 100:
        parser.error("At least 100 bootstrap replicates are required")
    with ZipFile(args.zip) as zf:
        map_rows = read_csv_member(zf, "map_runs.csv")
        staircase_rows = read_csv_member(zf, "hysteresis_staircase_levels.csv")
    phase, phase_counts, disagreements, changes = phase_bins(map_rows)
    currents, plv, seed_counts = paired_plv(staircase_rows, args.bootstrap_reps)
    image = render(phase, phase_counts, disagreements, changes, len(map_rows), currents, plv, seed_counts)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Description", "Supplementary phase-estimator agreement stratified by PLV and current-staircase PLV. Data: 20261005_222327 ZIP, raw/map_runs.csv and raw/hysteresis_staircase_levels.csv. Paired seed bootstrap, pointwise percentile 95% CI.")
    metadata.add_text("Software", "Pillow; reproducible source: make_article1_literature_method_checks.py")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(args.output, format="PNG", dpi=(300, 300), pnginfo=metadata, optimize=True)
    print(f"Saved: {args.output}")
    print(f"Phase pairs: {sum(phase_counts.values())}/{len(map_rows)}; groups: {phase_counts}; >35° disagreements: {disagreements}; changed binary labels: {changes}/{len(map_rows)}")
    print(f"PLV: paired seed counts {sorted(set(n for hold in seed_counts.values() for n in hold.values()))}, {len(currents)} currents from {currents[0]} to {currents[-1]} pA, holds 5 and 15 s")
    for hold in (5000, 15000):
        print(f"{hold // 1000} s, 6 pA: up={plv[hold][6.0]['up'][0]:.3f}, down={plv[hold][6.0]['down'][0]:.3f}, down-up={plv[hold][6.0]['delta']}")


if __name__ == "__main__":
    main()
