"""Export the verified current maps and matched limb traces for the browser explorer."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from run_afferent_surface import (
    CHANNELS, DURATION_MS, METRICS, ONSET_MS, Waveform, full_record,
    make_control, simulate, waveform_template,
)
from run_surface_inertia import allocate_with_inertia, verify_sources
from terrain_protocol import CLASS_NAMES

SEED = 11
FIRST_MS = 4600
LAST_MS = 8000
SAMPLE_MS = 10
SOURCE = Path(__file__).resolve().parent


def condition_key(family, dose):
    return 'control' if family == 'control' else f'{family}-{dose:g}'


def read_study(study):
    manifest = json.loads((study / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'complete' or not manifest['feedback'] or manifest['channel'] != 'Ia_F':
        raise ValueError('A completed closed-loop Ia-F current-map study is required.')
    verify_sources(manifest)
    profiles = [Waveform(**wave) for wave in manifest['profiles']]
    control = ('control', 0.0)
    conditions = [control, *((wave.family, wave.dose) for wave in profiles)]
    levels = manifest['map_levels']
    grid = set(product(levels, repeat=2))
    points = sorted(grid | {tuple(point) for point in manifest['slice_points']})
    seeds = set(manifest['seeds'])
    records = {}
    with (study / 'runs.csv').open(newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            point = (int(row['jf']), int(row['je']))
            condition = (row['family'], float(row['dose']))
            key = (point, condition, int(row['seed']))
            if key in records or row['atlas_class'] not in CLASS_NAMES:
                raise ValueError(f'Duplicate or invalid result: {key}')
            records[key] = row
    expected = set(product(points, conditions, seeds))
    if records.keys() != expected or manifest['rows'] != len(expected):
        raise ValueError('The current map has missing or unexpected combinations.')
    return manifest, profiles, conditions, points, seeds, records


def trace_job(job):
    import numpy as np
    from run_terrain_tz import late_score, standardized_ou

    point, profiles, sigma, ou_seed, inertia_factor, joint_limits_deg, expected = job
    setup = allocate_with_inertia(*point, SEED, inertia_factor, joint_limits_deg)
    prefix, checkpoint, control, control_score = make_control(setup, True)
    times = np.arange(FIRST_MS, LAST_MS + 1, SAMPLE_MS)
    indexes = times - 1
    rng = np.random.default_rng(np.random.SeedSequence([ou_seed, SEED]))
    innovations = rng.standard_normal(DURATION_MS - ONSET_MS)
    ou = {wave.tau_ms: standardized_ou(innovations, wave.tau_ms)
          for wave in profiles if wave.family == 'noise'}
    traces = {}

    def store(key, record, score, injected):
        row = expected[key]
        if score['atlas_type'] != row['atlas_class']:
            raise ValueError(f'Class changed when replaying {point}, seed {SEED}, {key}.')
        np.testing.assert_allclose(
            [score[field] for field in METRICS.values()],
            [float(row[name]) for name in METRICS], rtol=1e-12, atol=1e-12,
        )
        traces[key] = {
            'q': np.round(np.rad2deg(record['q'][indexes]), 3).tolist(),
            'flex': np.round(record['F_flex'][indexes], 4).tolist(),
            'ext': np.round(record['F_ext'][indexes], 4).tolist(),
            'surface': np.round(injected[indexes], 4).tolist(),
            'class': row['atlas_class'],
        }

    store('control', control, control_score, np.zeros(DURATION_MS))
    for wave in profiles:
        template, _ = waveform_template(wave, ONSET_MS, ou)
        injected = wave.dose * sigma * template
        state = tuple(arr.copy() for arr in checkpoint)
        suffix = simulate(setup, state, True, ONSET_MS, DURATION_MS, injected, CHANNELS.index('Ia_F'))
        record = full_record(prefix, suffix)
        store(condition_key(wave.family, wave.dose), record, late_score(record),
              np.r_[np.zeros(ONSET_MS), injected])
    return point, traces


def export(study, output, workers):
    manifest, profiles, conditions, points, seeds, records = read_study(study)
    inertia_factor = manifest.get('inertia_factor', 1)
    joint_limits_deg = manifest.get('joint_limits_deg')
    jobs = [
        (point, profiles, manifest['sigma_ia_f'], manifest['ou_seed'], inertia_factor, joint_limits_deg, {
            condition_key(*condition): records[point, condition, SEED] for condition in conditions
        })
        for point in points
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        traces = dict(pool.map(trace_job, jobs))
    antiphase = 'antiphase_peaks'
    nodes = {}
    for point in points:
        control = {seed for seed in seeds if records[point, conditions[0], seed]['atlas_class'] == antiphase}
        node = {}
        for condition in conditions:
            key = condition_key(*condition)
            classes = {seed: records[point, condition, seed]['atlas_class'] for seed in seeds}
            target = {seed for seed, name in classes.items() if name == antiphase}
            node[key] = {
                'count': len(target), 'gained': len(target - control), 'lost': len(control - target),
                'classes': dict(sorted(Counter(classes.values()).items())),
                'trace': traces[point][key],
            }
        nodes[f'{point[0]},{point[1]}'] = node
    data = {
        'study': study.name, 'runsSha256': hashlib.sha256((study / 'runs.csv').read_bytes()).hexdigest(),
        'channel': manifest['channel'], 'sampleCount': len(seeds), 'reference': manifest['reference'],
        'mapLevels': manifest['map_levels'], 'slicePoints': manifest['slice_points'],
        'conditions': {condition_key(w.family, w.dose): vars(w) for w in profiles},
        'firstMs': FIRST_MS, 'lastMs': LAST_MS, 'stepMs': SAMPLE_MS, 'onsetMs': ONSET_MS,
        'scoreMs': [manifest['score_start_ms'], manifest['end_ms']],
        'threshold': 0.70, 'traceSeed': SEED, 'nodes': nodes,
    }
    variable = 'surfaceStudy'
    if inertia_factor != 1:
        variable = 'surfaceStudyHighInertia'
    if 'inertia' in manifest:
        data.update(inertiaFactor=inertia_factor, inertia=manifest['inertia'],
                    inertiaReference=manifest['inertia_reference'])
    if joint_limits_deg is not None:
        data['jointLimitsDeg'] = joint_limits_deg
    if output is None:
        filename = 'data.js' if inertia_factor == 1 else f'data-inertia-{inertia_factor:g}.js'
        output = SOURCE / 'explorer' / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    output.write_text(f'window.{variable} = {content};\n', encoding='utf-8')
    print(f'{len(points)} current pairs, {len(points) * len(conditions)} verified trajectories. {output}')


if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    export(args.study, args.output, args.workers)
