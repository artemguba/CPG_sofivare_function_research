"""Recompute the matched surface atlas with changed inertia or joint stops."""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from run_afferent_surface import (
    CHANNELS, DURATION_MS, METRICS, ONSET_MS, RECORD_KEYS, Waveform, allocate,
    full_record, make_control, simulate, waveform_template, write_rows,
)
from terrain_protocol import CLASS_NAMES, DT_MS, SCORE_START_MS

SOURCE = Path(__file__).resolve().parent
INERTIA_INDEX = 6  # J in experiment.article1_muscle.model.extract's limb vector.
FIELDS = ('jf', 'je', 'seed', 'family', 'dose', 'atlas_class', *METRICS, 'q_min_deg', 'q_max_deg')
UNBOUNDED_KERNEL_SHA256 = 'c1d424a1c8e614174d671b850cc57daf8914a77691166222a4f7042aa8ef2cca'


def allocate_with_inertia(jf, je, seed, factor, joint_limits_deg=None):
    args, state, flex_drive, ext_drive, pulse, projection = allocate(jf, je, seed)
    if factor != 1 or joint_limits_deg is not None:
        limb = args[-1].copy()
        limb[INERTIA_INDEX] *= factor
        if joint_limits_deg is not None:
            import numpy as np

            bounds = np.deg2rad(joint_limits_deg)
            if not bounds[0] <= state[7][0] <= bounds[1]:
                raise ValueError('The initial limb angle must be inside the joint stops.')
            limb = np.r_[limb, bounds]
        args = (*args[:-1], limb)
    return args, state, flex_drive, ext_drive, pulse, projection


def verify_sources(manifest):
    for name, digest in manifest['source_sha256'].items():
        contents = (SOURCE / name).read_bytes().replace(b'\r\n', b'\n')
        platform_variants = (contents, contents.replace(b'\n', b'\r\n'))
        if (name, digest) == ('afferent_kernel.py', UNBOUNDED_KERNEL_SHA256):
            # The frozen atlas predates the optional stops. Replays use the same
            # unbounded path and independently validate the saved metrics.
            continue
        if not any(hashlib.sha256(variant).hexdigest() == digest for variant in platform_variants):
            raise ValueError(f'The archived implementation differs from {name}.')
    subprocess.run(
        ['git', 'diff', '--quiet', manifest['model_commit'], '--', '02_code'],
        cwd=SOURCE.parent, check=True,
    )


def run_job(job):
    import numpy as np
    from run_terrain_tz import late_score, standardized_ou

    point, seed, factor, joint_limits_deg, profiles, sigma, ou_seed, shard = job
    setup = allocate_with_inertia(*point, seed, factor, joint_limits_deg)
    prefix, checkpoint, control, control_score = make_control(setup, True)
    bounds = setup[0][-1][-2:] if joint_limits_deg is not None else None

    def row(family, dose, record, score):
        if score['atlas_type'] not in CLASS_NAMES or not all(
            np.isfinite(record[name]).all() for name in RECORD_KEYS
        ):
            raise ValueError(f'Invalid trajectory or class for {point}, seed {seed}, {family} {dose}.')
        q = record['q']
        omega = record['omega']
        lo, hi = float(q.min()), float(q.max())
        if bounds is not None:
            lower, upper = bounds
            if lo < lower or hi > upper or np.any(omega[q == lower] < 0) or np.any(omega[q == upper] > 0):
                raise ValueError(f'Joint stops were violated at {point}, seed {seed}, {family} {dose}.')
        return dict(zip(FIELDS, (*point, seed, family, dose, score['atlas_type'],
                                *(score[field] for field in METRICS.values()),
                                math.degrees(lo), math.degrees(hi))))

    results = [row('control', 0.0, control, control_score)]
    rng = np.random.default_rng(np.random.SeedSequence([ou_seed, seed]))
    innovations = rng.standard_normal(DURATION_MS - ONSET_MS)
    ou = {tau: standardized_ou(innovations, tau)
          for tau in {wave.tau_ms for wave in profiles if wave.family == 'noise'}}
    for wave in profiles:
        template, _ = waveform_template(wave, ONSET_MS, ou)
        state = tuple(arr.copy() for arr in checkpoint)
        suffix = simulate(setup, state, True, ONSET_MS, DURATION_MS,
                          wave.dose * sigma * template, CHANNELS.index('Ia_F'))
        record = full_record(prefix, suffix)
        results.append(row(wave.family, wave.dose, record, late_score(record)))
    write_rows(shard, FIELDS, results)


def experiment(reference, output, factor, workers, joint_limits_deg=None):
    if not math.isfinite(factor) or factor < 1 or (factor == 1 and joint_limits_deg is None):
        raise ValueError('Specify increased inertia or add joint stops at the original inertia.')
    if joint_limits_deg is not None:
        lower, upper = joint_limits_deg
        if not 0 <= lower < upper <= 180:
            raise ValueError('Joint-stop angles must be ordered within 0–180 degrees.')
    source = (reference / 'manifest.json').read_bytes()
    baseline = json.loads(source)
    if (baseline['status'], baseline['channel'], baseline['feedback'],
            baseline['dt_ms'], baseline['onset_ms'], baseline['score_start_ms'], baseline['end_ms']) != (
            'complete', 'Ia_F', True, DT_MS, ONSET_MS, SCORE_START_MS, DURATION_MS):
        raise ValueError('The source must be a complete matched study at the standard time settings.')
    if baseline.get('inertia_factor', 1) != 1:
        raise ValueError('Use the original-inertia study as the reference.')
    verify_sources(baseline)
    profiles = [Waveform(**wave) for wave in baseline['profiles']]
    control = ('control', 0.0)
    conditions = (control, *((wave.family, wave.dose) for wave in profiles))
    levels = baseline['map_levels']
    grid = set(product(levels, repeat=2))
    points = grid | {tuple(point) for point in baseline['slice_points']}
    focal = tuple(baseline['reference'])
    seeds = baseline['seeds']
    expected = {(*point, seed, *condition) for point, seed, condition in product(points, seeds, conditions)}
    limb = allocate(*focal, seeds[0])[0][-1]
    original_inertia = float(limb[INERTIA_INDEX])
    if not math.isclose(original_inertia, limb[0] * limb[1] ** 2 / 3):
        raise ValueError('The stored limb moment of inertia disagrees with the pendulum geometry.')
    protocol = {key: baseline[key] for key in (
        'model_commit', 'source_sha256', 'feedback', 'channel', 'reference', 'map_levels',
        'slice_points', 'seeds', 'sigma_ia_f', 'profiles', 'ou_seed', 'dt_ms',
        'onset_ms', 'score_start_ms', 'end_ms',
    )}
    protocol['source_sha256'] = dict(
        protocol['source_sha256'],
        **{'afferent_kernel.py': hashlib.sha256((SOURCE / 'afferent_kernel.py').read_bytes()).hexdigest()},
    )
    protocol.update(inertia_factor=factor, inertia_reference=original_inertia,
                    inertia=original_inertia * factor,
                    joint_limits_deg=joint_limits_deg,
                    baseline_manifest_sha256=hashlib.sha256(source).hexdigest(),
                    inertia_runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    shards = output / 'shards'
    shards.mkdir(parents=True, exist_ok=True)
    protocol_path = output / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
        raise ValueError('The output directory belongs to another protocol.')
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    jobs = []
    paths = []
    for point, seed in product((focal, *sorted(points - {focal})), seeds):
        shard = shards / f'{point[0]}_{point[1]}_{seed:02}.csv'
        paths.append(shard)
        if not shard.exists():
            jobs.append((point, seed, factor, joint_limits_deg, profiles, baseline['sigma_ia_f'], baseline['ou_seed'], shard))
    print(f'J {original_inertia:.6g} -> {original_inertia * factor:.6g} kg m^2. '
          f'{len(jobs)} matched jobs to simulate.', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(run_job, jobs), start=1):
            if count % 25 == 0 or count == len(jobs):
                print(f'{count}/{len(jobs)} matched jobs finished.', flush=True)
    records = {}
    for path in paths:
        with path.open(newline='', encoding='utf-8') as stream:
            for record in csv.DictReader(stream):
                key = (*(int(record[k]) for k in ('jf', 'je', 'seed')), record['family'], float(record['dose']))
                if key in records or record['atlas_class'] not in CLASS_NAMES:
                    raise ValueError(f'Duplicate or invalid result: {key}')
                records[key] = record
    if records.keys() != expected:
        raise ValueError('The recomputed atlas is incomplete.')
    write_rows(output / 'runs.csv', FIELDS, (records[key] for key in sorted(expected)))
    manifest = dict(protocol, status='complete', rows=len(records))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Completed {len(records)} verified records.', flush=True)


if __name__ == '__main__':
    for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--factor', type=float, default=10)
    parser.add_argument('--joint-limits', nargs=2, type=float, metavar=('MIN_DEG', 'MAX_DEG'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    experiment(args.reference, args.output, args.factor, args.workers, args.joint_limits)
