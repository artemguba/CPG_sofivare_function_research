"""Paired additive surface-input experiment at the Article 1 current pairs."""

import argparse
import csv
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

from terrain_protocol import (
    DT_MS, DURATION_MS, MAP_POINTS, ONSET_MS, OU_TAUS_MS, PULSE_MS, PULSE_PHASES,
    REPRESENTATIVES, SCORE_START_MS, SEEDS, SINE_PERIODS_MS, SPECIAL_POINTS,
)

CHANNELS = ('Ia_F', 'II_F', 'Ib_F', 'Ia_E', 'II_E', 'Ib_E')
LEVELS = (0.5, 1.0, 2.0)
POINTS = tuple(dict.fromkeys((*REPRESENTATIVES, *MAP_POINTS)))
RECORD_KEYS = ('F_flex', 'F_ext', 'q', 'omega', 'afferents')
PARAMS = ('a', 'b', 'c', 'd', 'W', 'tau', 'Qapp', 'Qaff', 'mus', 'limb')
STATE = ('V', 'U', 'Vp', 'Up', 'Isyn', 'out', 'mus_state', 'qw', 'aff')
METRICS = {'C': 'C', 'period_ms': 'period_ms', 'phase_error_deg': 'phase_error_peaks_deg'}
FIELDS = (
    'jf', 'je', 'seed', 'feedback', 'channel', 'scale', 'family', 'dose', 'period_ms',
    'tau_ms', 'phase', 'map', 'status', 'reason', 'onset_ms', 'offset_ms',
    'amplitude', 'drive_rms', 'class_control', 'class_loaded',
    'classifier_reason_control', 'classifier_reason_loaded', 'class_changed',
    *(f'{key}_{arm}' for key in METRICS for arm in ('control', 'loaded', 'delta')),
    'C400_delta', 'cycle1_period_delta', 'cycle10_period_delta',
)
WORKER = {}


@dataclass(frozen=True)
class Waveform:
    family: str
    dose: float = 2.0
    period_ms: int = 0
    tau_ms: int = 0
    phase: float = 0.0


MAP_WAVES = (Waveform('sine', period_ms=150), Waveform('step'), Waveform('noise', tau_ms=100))
SUSTAINED = (
    *(Waveform('sine', dose, period_ms=period) for dose, period in product(LEVELS, SINE_PERIODS_MS)),
    *(Waveform('step', dose) for dose in LEVELS),
    *(Waveform('noise', dose, tau_ms=tau) for dose, tau in product(LEVELS, OU_TAUS_MS)),
)
PULSES = tuple(Waveform('pulse', dose, phase=phase) for dose, phase in product(LEVELS, PULSE_PHASES))


def design(point):
    """Use the previous six-point sweep and selected conditions on the local grid."""
    if point in REPRESENTATIVES:
        yield from (('native', wave) for wave in SUSTAINED)
        if point in SPECIAL_POINTS:
            yield from (('native', wave) for wave in PULSES)
        yield from (('equal_rms', wave) for wave in MAP_WAVES)
    elif point in MAP_POINTS:
        yield from (('native', wave) for wave in MAP_WAVES)


def allocate(jf, je, seed):
    import numpy as np
    from experiment.article1_muscle.model import (
        DT_REF_MS, NOISE_PERCENT, Segment, V_PEAK, currents_at, extract,
    )
    from experiment.fullsys import build_fullsys

    np.random.seed(seed)
    model = extract(build_fullsys(seed=seed, disabled=None, ic_noise_std=0.5))
    params = model['params']
    syn = (params['W'] != 0) | (model['state']['Isyn'] != 0)
    row_ptr = np.r_[0, syn.sum(axis=1).cumsum()]
    cols = np.nonzero(syn)[1]
    args = tuple(params[key] for key in PARAMS)
    args = (*args[:8], row_ptr, cols, *args[8:])
    state = tuple(model['state'][key].copy() for key in STATE)
    samples = np.arange(round(DURATION_MS / DT_MS))
    z = np.random.normal(size=(len(samples), 2))
    segments = [Segment(0.0, DURATION_MS, jf, jf, je, je)]
    f, e = currents_at(segments, samples * DT_MS, i_min=0.0, i_max=250.0)
    scale = np.sqrt(DT_REF_MS / DT_MS)
    f = f + np.maximum(np.abs(f), 1.0) * NOISE_PERCENT * scale * z[:, 0]
    e = e + np.maximum(np.abs(e), 1.0) * NOISE_PERCENT * scale * z[:, 1]
    return args, state, f, e, V_PEAK * DT_REF_MS / DT_MS, params['Qaff']


def simulate(setup, state, feedback, start, end, injected, channel):
    from afferent_kernel import integrate

    args, _, f, e, pulse, _ = setup
    stride = round(1 / DT_MS)
    segment = slice(start * stride, end * stride)
    return integrate(DT_MS, pulse, f[segment], e[segment], injected, channel, feedback,
                     stride, *args, *state)


def full_record(prefix, suffix):
    import numpy as np

    rec = {key: np.concatenate((first, last)) for key, first, last in zip(RECORD_KEYS, prefix, suffix)}
    rec['t_ms'] = np.arange(1, DURATION_MS + 1, dtype=float)
    return rec


def make_control(setup, feedback):
    import numpy as np
    from run_terrain_tz import late_score

    state = tuple(arr.copy() for arr in setup[1])
    prefix = simulate(setup, state, feedback, 0, ONSET_MS, np.zeros(ONSET_MS), 0)
    checkpoint = tuple(arr.copy() for arr in state)
    suffix = simulate(setup, state, feedback, ONSET_MS, DURATION_MS,
                      np.zeros(DURATION_MS - ONSET_MS), 0)
    rec = full_record(prefix, suffix)
    return prefix, checkpoint, rec, late_score(rec)


def calibrate(job):
    import numpy as np

    jf, je, seed = job
    setup = allocate(jf, je, seed)
    _, _, rec, _ = make_control(setup, True)
    keep = rec['t_ms'] >= SCORE_START_MS
    return jf, je, seed, np.var(rec['afferents'][keep], axis=0), np.linalg.norm(setup[-1], axis=0)


def check_controls():
    import numpy as np
    from experiment.article1_muscle.model import static
    from run_terrain_tz import late_score
    from run_terrain import simulate as torque_simulate

    for jf, je in REPRESENTATIVES:
        setup = allocate(jf, je, 0)
        _, _, control, score = make_control(setup, True)
        reference = static(jf, je, 0, duration_ms=DURATION_MS, dt_ms=DT_MS, i_max=250.0)
        for name in ('t_ms', 'F_flex', 'F_ext', 'q'):
            np.testing.assert_array_equal(control[name], reference[name], err_msg=f'{jf},{je} {name}')
        assert score['atlas_type'] == late_score(reference)['atlas_type']
        zero = np.zeros(DURATION_MS)
        other, _ = torque_simulate(jf, je, 0, zero, zero)
        np.testing.assert_array_equal(control['afferents'], other['afferents'])
        print(f'({jf},{je}): atlas and prior recorded afferents agree exactly', flush=True)

    _, checkpoint, _, _ = make_control(setup, False)
    level = np.zeros(DURATION_MS - ONSET_MS)
    level[:200] = 0.5
    for channel in range(len(CHANNELS)):
        state = tuple(arr.copy() for arr in checkpoint)
        loaded = simulate(setup, state, False, ONSET_MS, DURATION_MS, level, channel)
        assert all(np.isfinite(x).all() for x in loaded)
        # With endogenous input off, a precomputed external drive must use only this column.
        modified = list(setup)
        args = list(setup[0])
        args[7] = args[7].copy()
        args[7][:, np.arange(len(CHANNELS)) != channel] = 0.0
        modified[0] = tuple(args)
        state = tuple(arr.copy() for arr in checkpoint)
        comparison = simulate(modified, state, False, ONSET_MS, DURATION_MS, level, channel)
        for actual, expected in zip(loaded, comparison):
            np.testing.assert_array_equal(actual, expected)
    print('All six additive pathways passed the zero-feedback isolation check', flush=True)


def waveform_template(wave, onset, ou):
    import numpy as np

    times = np.arange(ONSET_MS, DURATION_MS)
    offset = onset + PULSE_MS if wave.family == 'pulse' else DURATION_MS
    active = (times >= onset) & (times < offset)
    if wave.family == 'sine':
        values = np.sin(2 * np.pi * (times - onset) / wave.period_ms)
    elif wave.family == 'noise':
        values = ou[wave.tau_ms]
    else:
        values = 1.0
    return np.where(active, values, 0.0), offset


def run_arm(point, seed, feedback, setup, seed_folder):
    import numpy as np
    from run_terrain_tz import late_score, phase_bracket, standardized_ou
    from experiment.article1_g_final.scoring import cycles_on_segment, early_raw

    prefix, checkpoint, control, control_score = make_control(setup, feedback)
    root = dict(jf=point[0], je=point[1], seed=seed, feedback=int(feedback))
    base = dict(class_control=control_score['atlas_type'],
                classifier_reason_control=control_score['atlas_reason'],
                **{f'{key}_control': control_score[name] for key, name in METRICS.items()})
    yield dict(**root, **base, channel='none', family='control', scale='control',
               class_loaded=control_score['atlas_type'], status='ok', class_changed=0)
    bracket, reason = phase_bracket(control, control_score) if point in SPECIAL_POINTS else (None, '')
    innovations = np.random.default_rng(np.random.SeedSequence([20261126, seed])).standard_normal(
        DURATION_MS - ONSET_MS)
    ou = {tau: standardized_ou(innovations, tau) for tau in OU_TAUS_MS}
    gains = WORKER['gains']
    native_scales = WORKER['sigmas']
    periods = {}
    early = {}
    for scale, wave in design(point):
        onset = ONSET_MS
        if wave.family == 'pulse' and bracket is not None:
            left, right = bracket
            onset = round(left + wave.phase * (right - left))
        template, offset = waveform_template(wave, onset, ou)
        unit_rms = np.sqrt(np.mean(template ** 2))
        on_map = scale == 'native' and point in MAP_POINTS and wave in MAP_WAVES
        for channel, name in enumerate(CHANNELS):
            row = dict(**root, **base, channel=name, scale=scale, family=wave.family,
                       dose=wave.dose if scale == 'native' else None,
                       period_ms=wave.period_ms or None, tau_ms=wave.tau_ms or None,
                       phase=wave.phase or None, map=int(on_map), status='ok')
            if wave.family == 'pulse' and (bracket is None or offset > SCORE_START_MS):
                yield dict(row, status='phase_unavailable', reason=reason or 'pulse_after_score_start')
                continue
            amplitude = wave.dose * native_scales[channel]
            if scale == 'equal_rms':
                amplitude = WORKER['common_rms'] / (gains[channel] * unit_rms)
            injected = amplitude * template
            state = tuple(arr.copy() for arr in checkpoint)
            suffix = simulate(setup, state, feedback, ONSET_MS, DURATION_MS, injected, channel)
            rec = full_record(prefix, suffix)
            if not all(np.isfinite(rec[key]).all() for key in RECORD_KEYS):
                raise FloatingPointError(f'Nonfinite integration at {row}')
            score = late_score(rec)
            row.update(amplitude=amplitude, drive_rms=amplitude * unit_rms * gains[channel],
                       onset_ms=onset, offset_ms=offset, class_loaded=score['atlas_type'],
                       classifier_reason_loaded=score['atlas_reason'],
                       class_changed=int(score['atlas_type'] != control_score['atlas_type']))
            for key, field in METRICS.items():
                row[f'{key}_loaded'] = score[field]
                row[f'{key}_delta'] = score[field] - control_score[field]
            if wave.family in ('step', 'pulse'):
                if onset not in early:
                    early[onset] = early_raw(control['t_ms'], control['F_flex'], control['F_ext'], onset)['early_C']
                row['C400_delta'] = early_raw(rec['t_ms'], rec['F_flex'], rec['F_ext'], onset)['early_C'] - early[onset]
            if wave.family == 'pulse':
                if offset not in periods:
                    periods[offset] = cycles_on_segment(
                        control['t_ms'], control['F_flex'], control['F_ext'], offset, DURATION_MS - 400, drop_edge=False)
                loaded_cycles = cycles_on_segment(
                    rec['t_ms'], rec['F_flex'], rec['F_ext'], offset, DURATION_MS - 400, drop_edge=False)
                for index in (1, 10):
                    if min(len(loaded_cycles), len(periods[offset])) >= index:
                        row[f'cycle{index}_period_delta'] = (
                            loaded_cycles[index - 1]['period_ms'] - periods[offset][index - 1]['period_ms'])
            if seed == 0 and point == (42, 42) and on_map:
                keep = slice(ONSET_MS - 50, ONSET_MS + 700)
                external = np.r_[np.zeros(50), injected[:700]]
                np.savez_compressed(seed_folder / f'trace_{int(feedback)}_{name}_{wave.family}.npz',
                                    t_ms=rec['t_ms'][keep] - ONSET_MS, surface=external,
                                    flex=rec['F_flex'][keep], ext=rec['F_ext'][keep],
                                    flex_control=control['F_flex'][keep], ext_control=control['F_ext'][keep])
            yield row


def initialise(sigmas, gains, common_rms):
    WORKER.update(sigmas=sigmas, gains=gains, common_rms=common_rms)


def write_rows(path, fields, rows):
    temporary = path.with_suffix('.partial')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def run_job(job):
    point, seed, path = job
    setup = allocate(*point, seed)
    rows = [row for feedback in (False, True) for row in run_arm(point, seed, feedback, setup, path.parent)]
    expected = 2 * (1 + len(CHANNELS) * sum(1 for _ in design(point)))
    if len(rows) != expected:
        raise RuntimeError(f'{path}: {len(rows)} rows, expected {expected}')
    write_rows(path, FIELDS, rows)
    return len(rows)


def experiment(output, workers):
    import numpy as np

    output.mkdir(parents=True, exist_ok=True)
    shards = output / 'shards'
    shards.mkdir(exist_ok=True)
    log_path = output / 'manifest.json'
    base = Path(__file__).resolve().parent
    source_hashes = {
        name: hashlib.sha256((base / name).read_bytes()).hexdigest()
        for name in ('run_afferent_surface.py', 'afferent_kernel.py', 'terrain_protocol.py',
                     'run_terrain_tz.py', 'run_terrain.py')
    }
    if log_path.exists():
        manifest = json.loads(log_path.read_text(encoding='utf-8'))
        if manifest['source_sha256'] != source_hashes:
            raise ValueError('Code differs from the saved run. Use a separate output folder.')
    else:
        start = perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            calibration = list(pool.map(calibrate, product_points(REPRESENTATIVES), chunksize=1))
        sigmas = np.sqrt(np.mean([row[3] for row in calibration], axis=0))
        gains = calibration[0][4]
        if not np.all([np.array_equal(row[4], gains) for row in calibration]):
            raise ValueError('Afferent routing varied between calibration controls.')
        if not (np.isfinite(sigmas).all() and (sigmas > 0).all() and (gains > 0).all()):
            raise ValueError(f'Cannot calibrate all six channels: {sigmas=}, {gains=}')
        common_rms = float(np.median(sigmas * gains))
        write_rows(output / 'calibration.csv', ('jf', 'je', 'seed', *CHANNELS),
                   (dict(jf=jf, je=je, seed=seed, **dict(zip(CHANNELS, variance)))
                    for jf, je, seed, variance, _ in calibration))
        manifest = dict(status='running', source_sha256=source_hashes,
                        model_commit='950e6cf05777e42158602eb9e505df7b9a6f2238',
                        points=POINTS, seeds=SEEDS, channels=CHANNELS, native_sigmas=sigmas.tolist(),
                        qaff_column_norms=gains.tolist(), common_rms=common_rms,
                        equal_rms_window_ms=[ONSET_MS, DURATION_MS], dt_ms=DT_MS,
                        score_window_ms=[SCORE_START_MS, DURATION_MS])
        log_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print(f'Calibrated {len(calibration)} controls in {perf_counter() - start:.1f}s. Sigma={sigmas}', flush=True)

    jobs = [((jf, je), seed, shards / f'{jf}_{je}_{seed:02}.csv')
            for jf, je, seed in product_points(POINTS)]
    counts = 0
    missing = [job for job in jobs if not job[2].exists()]
    print(f'{len(missing)} of {len(jobs)} paired jobs to run with {workers} workers', flush=True)
    if missing:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialise,
                                 initargs=(manifest['native_sigmas'], manifest['qaff_column_norms'],
                                           manifest['common_rms'])) as pool:
            running = [pool.submit(run_job, job) for job in missing]
            for done, future in enumerate(as_completed(running), 1):
                counts += future.result()
                if done == 1 or done % 10 == 0 or done == len(running):
                    print(f'{done}/{len(running)} jobs, {counts} new condition records', flush=True)

    start = perf_counter()
    summary = {}
    def records():
        for point, seed, path in jobs:
            with path.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            expected = 2 * (1 + len(CHANNELS) * sum(1 for _ in design(point)))
            if len(rows) != expected:
                raise ValueError(f'Incomplete result shard: {path}')
            for row in rows:
                status = row['status']
                summary[status] = summary.get(status, 0) + 1
                yield row
    write_rows(output / 'runs.csv', FIELDS, records())
    manifest.update(status='complete', rows=sum(summary.values()), run_statuses=summary)
    log_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Complete: {summary}, assembled in {perf_counter() - start:.1f}s', flush=True)


def product_points(points):
    return ((jf, je, seed) for (jf, je), seed in product(points, SEEDS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--check-controls', action='store_true')
    args = parser.parse_args()
    if args.check_controls:
        check_controls()
    elif args.output is not None and args.workers > 0:
        experiment(args.output, args.workers)
    else:
        parser.error('provide --output and a positive worker count, or --check-controls')


if __name__ == '__main__':
    main()
