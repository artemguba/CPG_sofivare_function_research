"""Render two matched control/exposure GIFs from the verified explorer traces."""

import argparse
import json
import math
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent / 'explorer'
CASES = (
    ('36,46', 'sine-2', 'sine.gif', 'Синус 150 мс · 2σ · токи (36, 46)'),
    ('36,36', 'step-2', 'step.gif', 'Ступенька 2σ · токи (36, 36)'),
)
CLASS_LABELS = {
    'antiphase_peaks': 'Близко к противофазе',
    'shifted_peaks': 'Смещённые пики',
    'unilateral': 'Односторонняя активность',
    'high_overlap': 'Сильное перекрытие',
    'irregular': 'Нерегулярный выход',
    'inactive': 'Нет мышечной активности',
}
PAPER = '#f7f5ef'
PANEL = '#fffdf8'
INK = '#172e33'
MUTED = '#50656a'
GRID = '#d7d9d0'
TEAL = '#187671'
RUST = '#a64c38'
WIDTH, HEIGHT = 820, 468


def fonts():
    normal = font_manager.findfont('DejaVu Sans')
    bold = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold'))
    return {
        'title': ImageFont.truetype(bold, 25),
        'label': ImageFont.truetype(bold, 18),
        'note': ImageFont.truetype(normal, 14),
        'detail': ImageFont.truetype(normal, 15),
    }


def limb(draw, cx, cy, angle, stroke, angle_limits):
    radius = 71
    rads = math.radians(angle)
    destination = (cx + radius * math.cos(rads), cy + radius * math.sin(rads))
    draw.arc((cx - radius, cy - radius, cx + radius, cy + radius), *angle_limits, fill=GRID, width=2)
    draw.line((cx - radius, cy, cx + radius, cy), fill=GRID)
    draw.line((cx, cy - radius, cx, cy + radius), fill=GRID)
    if angle_limits != (0, 360):
        for stop in map(math.radians, angle_limits):
            endpoints = [(cx + r * math.cos(stop), cy + r * math.sin(stop)) for r in (radius - 6, radius + 6)]
            draw.line(endpoints, fill=MUTED, width=2)
    draw.line(((cx, cy), destination), fill=stroke, width=10)
    ex, ey = destination
    draw.ellipse((ex - 6, ey - 6, ex + 6, ey + 6), fill=stroke)
    draw.ellipse((cx - 9, cy - 9, cx + 9, cy + 9), fill=PANEL, outline=stroke, width=3)


def force_plot(draw, traces, left, frame_index, max_force, study, font):
    right, top, bottom = left + 327, 323, 394
    n = len(traces['flex'])

    def x(i):
        return left + i / (n - 1) * (right - left)

    def y(force):
        return bottom - force / max_force * (bottom - top)

    for level in (0, max_force):
        draw.line((left, y(level), right, y(level)), fill=GRID)
        draw.text((left - 4, y(level)), f'{level:g}', fill=MUTED, font=font, anchor='rm')
    for sec in (5, 6, 7, 8):
        i = (1000 * sec - study['firstMs']) / study['stepMs']
        draw.text((x(i), bottom + 7), '8 с' if sec == 8 else str(sec), font=font, fill=MUTED, anchor='mt')
    onset = (study['onsetMs'] - study['firstMs']) / study['stepMs']
    draw.line((x(onset), top, x(onset), bottom), fill='#949689', width=2)
    for name, color in (('flex', TEAL), ('ext', RUST)):
        draw.line([(x(i), y(f)) for i, f in enumerate(traces[name])], fill=color, width=2)
    draw.line((x(frame_index), top, x(frame_index), bottom), fill=INK, width=2)


def render_case(study, output, pair, condition, filename, title):
    font = fonts()
    node = study['nodes'][pair]
    arms = [node['control'], node[condition]]
    max_force = math.ceil(max(max(arm['trace'][force]) for arm in arms for force in ('flex', 'ext')))
    if study.get('inertiaFactor', 1) > 1:
        title += f' · J ×{study["inertiaFactor"]:g}'
    limits = tuple(study.get('jointLimitsDeg', (0, 360)))
    frames = []
    for i in range(0, len(arms[0]['trace']['q']), 2):
        image = Image.new('RGB', (WIDTH, HEIGHT), PAPER)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, WIDTH, 5), fill=INK)
        draw.text((22, 21), title, font=font['title'], fill=INK)
        t_ms = study['firstMs'] + i * study['stepMs']
        label = f't = {t_ms / 1000:.2f} с'.replace('.', ',')
        draw.text((WIDTH - 22, 27), label, font=font['detail'], fill=MUTED, anchor='ra')
        for offset, label, arm, color in zip((22, 417), ('Контроль', 'С сигналом поверхности'), arms, (MUTED, TEAL)):
            end = offset + 381
            draw.rounded_rectangle((offset, 66, end, 424), radius=9, fill=PANEL, outline=GRID)
            draw.text((offset + 14, 81), label, font=font['label'], fill=INK)
            class_label = CLASS_LABELS[arm['trace']['class']]
            draw.text((offset + 14, 110), class_label + ' · реализация ' + str(study['traceSeed']),
                      font=font['note'], fill=MUTED)
            draw.text((offset + 14, 130), f'Противофаза в серии · {arm["count"]} из {study["sampleCount"]}',
                      font=font['note'], fill=MUTED)
            angle = arm['trace']['q'][i]
            shown_angle = angle if 'jointLimitsDeg' in study else angle % 360
            limb(draw, (offset + end) / 2, 226, angle, color, limits)
            draw.text((offset + 14, 302), f'Силы мышц · мод. ед.     Угол {round(shown_angle)}°',
                      font=font['note'], fill=MUTED)
            force_plot(draw, arm['trace'], offset + 31, i, max_force, study, font['note'])
        draw.text((23, 440), 'Сгибатель', font=font['note'], fill=TEAL)
        draw.text((124, 440), 'Разгибатель', font=font['note'], fill=RUST)
        if 'jointLimitsDeg' in study:
            draw.text((265, 440), f'Упоры {limits[0]:g}–{limits[1]:g}°', font=font['note'], fill=MUTED)
        draw.text((WIDTH - 22, 440), 'Начало воздействия 5 с · скорость 0,4×', anchor='ra',
                  font=font['note'], fill=MUTED)
        frames.append(image)
    palette = frames[0].quantize(colors=128)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(output / filename, save_all=True, append_images=indexed[1:], duration=50, loop=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data.js')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    payload = args.data.read_text(encoding='utf-8').split('=', 1)[1]
    study = json.loads(payload.strip().removesuffix(';'))
    output = args.output or ROOT / 'media'
    if args.output is None and study.get('inertiaFactor', 1) > 1:
        output /= f'inertia-{study["inertiaFactor"]:g}'
    output.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        render_case(study, output, *case)
