"""Run the Article 1 terrain protocol with matched unloaded controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import sys

from terrain_protocol import (
    DT_MS, DURATION_MS, MAP_CONDITIONS, N_SEEDS, ONSET_MS, PULSE_MS, RECORD_MS,
    REPRESENTATIVES, SCORE_START_MS, SEEDS, SPECIAL_POINTS, STEP_AMPLITUDES, plan,
    protocol_metadata,
)


FAMILIES_WITH_CYCLES = ('step', 'pulse')
AFFERENTS = ('Ia_F', 'II_F', 'Ib_F', 'Ia_E', 'II_E', 'Ib_E')
EARLY_RMS_FIELDS = tuple(f'early_rms_{name}' for name in AFFERENTS)
RUN_KEY = ('jf', 'je', 'seed', 'condition')
SCORES = {
    'class': 'atlas_type', 'reason': 'atlas_reason', 'C': 'C', 'T_ms': 'period_ms',
    'freq_hz': 'freq_hz', 'phase_error_deg': 'phase_error_peaks_deg',
}
METRICS = ('C', 'T_ms', 'freq_hz', 'phase_error_deg')
EARLY_FIELDS = (*EARLY_RMS_FIELDS, 'early_Qaff_rms', 'C400_off', 'C400_on', 'delta_C400')
RUN_FIELDS = (
    *RUN_KEY, 'family', 'representatives', 'map', 'dt_ms', 'status', 'status_reason',
    'onset_ms', 'offset_ms', 'amplitude_nm', 'period_ms', 'sigma_nm', 'tau_ms', 'phase',
    'damping', 'applied_step_nm', 'assessment',
    *(f'{key}_{arm}' for key in SCORES for arm in ('off', 'on')),
    *(f'delta_{key}' for key in METRICS), 'class_changed', *EARLY_FIELDS,
)
CYCLE_FIELDS = (
    *RUN_KEY, 'phase', 'window', 'arm', 'cycle_index', 't_from_ref_ms',
    'cycle_start_ms', 'cycle_end_ms', 'edge_cycle', 'C', 'T_ms',
)
TRACE_SIGNALS = ('torque', 'F_flex', 'F_ext', *AFFERENTS)
TRACE_FIELDS = (
    *RUN_KEY, 't_rel_ms', 'offset_rel_ms',
    *(f'{key}_{arm}' for key in TRACE_SIGNALS for arm in ('on', 'off')),
)
TRACE_BEFORE_MS = 40
TRACE_AFTER_MS = 400
SURFACE_SEED_SALT = 20261125


def standardized_ou(innovations, tau_ms):
    """Sample a stationary unit-SD OU trace on the fixed recording grid."""
    from scipy.signal import lfilter

    exponent = -RECORD_MS / tau_ms
    increments = innovations * math.sqrt(-math.expm1(2.0 * exponent))
    increments[0] = innovations[0]
    return lfilter([1.0], [1.0, -math.exp(exponent)], increments)


def mechanical_profile(condition, onset_ms, innovations, ou_cache):
    """Return the prescribed torque, damping and exclusive offset time."""
    import numpy as np

    times = np.arange(0, DURATION_MS, RECORD_MS)
    offset_ms = onset_ms + PULSE_MS if condition.family == 'pulse' else DURATION_MS
    active = (times >= onset_ms) & (times < offset_ms)
    if condition.family == 'sine':
        torque = condition.amplitude_nm * np.sin(2 * np.pi * (times - onset_ms) / condition.period_ms)
    elif condition.family == 'noise' and condition.sigma_nm:
        tau = condition.tau_ms
        if tau not in ou_cache:
            ou_cache[tau] = standardized_ou(innovations, tau)
        torque = condition.sigma_nm * ou_cache[tau]
    elif condition.family in FAMILIES_WITH_CYCLES:
        torque = -condition.amplitude_nm
    else:
        torque = 0.0
    return np.where(active, torque, 0.0), np.where(active, condition.damping, 0.0), offset_ms


def phase_bracket(rec, control_score):
    import numpy as np
    from experiment.article1_g_final.classify import AMP_MIN_F
    from run_terrain import baseline_peaks

    amp = control_score.get('amp_flex', math.nan)
    if amp is None or not math.isfinite(amp) or amp < AMP_MIN_F:
        return None, 'low_control_flexor_amplitude'
    peaks = baseline_peaks(rec)
    peaks = peaks[(peaks >= ONSET_MS) & (peaks < SCORE_START_MS)]
    if len(peaks) < 2:
        return None, 'fewer_than_two_reference_flexor_peaks'
    start, end = peaks[:2]
    if end <= start or not np.isfinite([start, end]).all():
        return None, 'invalid_reference_cycle'
    return (float(start), float(end)), ''


def late_score(rec):
    from experiment.article1_g_final.scoring import score_static_rec

    # The atlas scorer selects the final SCORE_MS. Give it the matched full record.
    return score_static_rec(rec)


def score_columns(score, arm):
    return {
        f'{label}_{arm}': score.get(name, math.nan if label in METRICS else None)
        for label, name in SCORES.items()
    }


def export_trace(base, loaded, onset_ms, offset_ms, key):
    times = loaded['t_ms']
    relative = times - onset_ms
    keep = (relative >= -TRACE_BEFORE_MS) & (relative <= TRACE_AFTER_MS)
    result = {'t_rel_ms': relative[keep]}
    for arm, rec in (('on', loaded), ('off', base)):
        for name in ('torque', 'F_flex', 'F_ext'):
            result[f'{name}_{arm}'] = rec[name][keep]
        for index, name in enumerate(AFFERENTS):
            result[f'{name}_{arm}'] = rec['afferents'][keep, index]
    return [
        {**key, 'offset_rel_ms': offset_ms - onset_ms, **dict(zip(result, values))}
        for values in zip(*result.values())
    ]


def cycle_records(base, loaded, condition, onset_ms, offset_ms, key):
    from experiment.article1_g_final.common import EDGE_CYCLE_MS
    from experiment.article1_g_final.scoring import cycles_on_segment

    # Start the recovery filter at removal. Keep complete initial cycles but
    # flag them, and keep Article 1's exclusion at the end of the record.
    is_pulse = condition.family == 'pulse'
    start_ms = offset_ms if is_pulse else onset_ms
    window = 'after_offset' if is_pulse else 'after_onset'
    records = []
    for arm, rec in (('off', base), ('on', loaded)):
        cycles = cycles_on_segment(
            rec['t_ms'], rec['F_flex'], rec['F_ext'], start_ms, DURATION_MS, drop_edge=False,
        )
        for cycle in cycles:
            start = cycle['t_peak_flex_ms']
            end = start + cycle['period_ms']
            if end > DURATION_MS - EDGE_CYCLE_MS:
                continue
            records.append({
                **key, 'phase': condition.phase, 'window': window, 'arm': arm,
                'cycle_index': cycle['cycle_index'], 't_from_ref_ms': start - start_ms,
                'cycle_start_ms': start, 'cycle_end_ms': end,
                'edge_cycle': int(start - start_ms < EDGE_CYCLE_MS),
                'C': cycle['C'], 'T_ms': cycle['period_ms'],
            })
    return records


def example_selected(point, seed, condition):
    return seed == 0 and point in SPECIAL_POINTS and (
        condition in MAP_CONDITIONS or (
            condition.family == 'pulse' and condition.amplitude_nm == max(STEP_AMPLITUDES)
        )
    )


def assert_finite(rec, key):
    import numpy as np

    for name in ('F_flex', 'F_ext', 'q', 'omega', 'torque', 'afferents'):
        if not np.isfinite(rec[name]).all():
            raise FloatingPointError(f'{key}: non-finite samples in {name}')


def run_point(job):
    import numpy as np
    from run_terrain import analyse, simulate

    point, seed, entries = job
    jf, je = point
    zero = np.zeros(DURATION_MS // RECORD_MS)
    base, matrix = simulate(jf, je, seed, zero, zero, duration=DURATION_MS, dt=DT_MS)
    assert_finite(base, (point, seed, 'control'))
    control_score = late_score(base)
    bracket, phase_reason = (None, '')
    if any(condition.family == 'pulse' for condition, _ in entries):
        bracket, phase_reason = phase_bracket(base, control_score)
    generator = np.random.default_rng(np.random.SeedSequence([SURFACE_SEED_SALT, seed]))
    innovations = generator.normal(size=len(zero))
    ou_cache = {}
    runs, cycles, traces = [], [], []

    for condition, stages in entries:
        family = condition.family
        key = dict(jf=jf, je=je, seed=seed, condition=condition.id)
        record = {
            **key, 'family': family, 'representatives': int('representatives' in stages),
            'map': int('map' in stages), 'dt_ms': DT_MS, 'status': 'ok',
            'amplitude_nm': condition.amplitude_nm, 'period_ms': condition.period_ms,
            'sigma_nm': condition.sigma_nm, 'tau_ms': condition.tau_ms,
            'phase': condition.phase, 'damping': condition.damping,
            'applied_step_nm': -condition.amplitude_nm if family in FAMILIES_WITH_CYCLES else None,
            'assessment': {'control': 'control', 'pulse': 'after_removal'}.get(family, 'under_load'),
            **score_columns(control_score, 'off'),
        }
        runs.append(record)
        if family == 'control':
            record.update(score_columns(control_score, 'on'), class_changed=0)
            continue

        onset = ONSET_MS
        if family == 'pulse':
            if bracket is None:
                record.update(status='phase_unavailable', status_reason=phase_reason)
                continue
            start, end = bracket
            onset = round((start + condition.phase * (end - start)) / RECORD_MS) * RECORD_MS
            if onset + PULSE_MS > SCORE_START_MS:
                record.update(status='phase_unavailable', status_reason='pulse_would_enter_scoring_window')
                continue

        torque, damping, offset = mechanical_profile(condition, onset, innovations, ou_cache)
        loaded, _ = simulate(jf, je, seed, torque, damping, duration=DURATION_MS, dt=DT_MS)
        assert_finite(loaded, (point, seed, condition.id))
        loaded_score = late_score(loaded)
        record.update(score_columns(loaded_score, 'on'), onset_ms=onset, offset_ms=offset)
        for metric in METRICS:
            record[f'delta_{metric}'] = record[f'{metric}_on'] - record[f'{metric}_off']
        record['class_changed'] = int(record['class_on'] != record['class_off'])
        metrics = analyse(base, loaded, matrix, onset)
        record.update({name: metrics[name] for name in EARLY_RMS_FIELDS + ('early_Qaff_rms',)})
        if family in FAMILIES_WITH_CYCLES:
            record.update({name: metrics[name] for name in ('C400_off', 'C400_on', 'delta_C400')})
            cycles.extend(cycle_records(base, loaded, condition, onset, offset, key))
        if example_selected(point, seed, condition):
            traces.extend(export_trace(base, loaded, onset, offset, key))
    return runs, cycles, traces


def check_baseline():
    """Future opt-in check against the frozen model at all six representatives."""
    import numpy as np
    from experiment.article1_g_final.common import SCORE_MS
    from experiment.article1_muscle.model import static
    from run_terrain import simulate

    if SCORE_MS != DURATION_MS - SCORE_START_MS:
        raise ValueError('The protocol and Article 1 scorer select different late windows.')
    zero = np.zeros(DURATION_MS // RECORD_MS)
    for jf, je in REPRESENTATIVES:
        probe, _ = simulate(jf, je, 0, zero, zero, duration=DURATION_MS, dt=DT_MS)
        ref = static(jf, je, 0, duration_ms=DURATION_MS, dt_ms=DT_MS, i_max=250.0)
        for name in ('t_ms', 'F_flex', 'F_ext', 'q'):
            np.testing.assert_array_equal(probe[name], ref[name], err_msg=f'{jf},{je}: {name}')
        probe_score, ref_score = late_score(probe), late_score(ref)
        for name in SCORES.values():
            np.testing.assert_equal(probe_score[name], ref_score[name], err_msg=f'{jf},{je}: {name}')
        print(f'({jf}, {je}): exact unloaded agreement over {DURATION_MS} ms', flush=True)


def input_hashes():
    from experiment.article1_g_final import classify, scoring
    from experiment.article1_muscle import model
    from experiment import fullsys
    from SpikingNN.core import Izh_net, Var_Limb
    import run_terrain
    import terrain_kernel
    import terrain_protocol

    modules = (classify, scoring, fullsys, model, Izh_net, Var_Limb, run_terrain, terrain_kernel, terrain_protocol)
    sources = {module.__name__: Path(module.__file__) for module in modules}
    sources[Path(__file__).stem] = Path(__file__)
    return {
        name: {'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in sources.items()
    }


def write_study(stage, output_dir, workers):
    output_dir = output_dir.resolve()
    staging = output_dir.with_name(f'.{output_dir.name}.partial')
    if output_dir.exists() or staging.exists():
        raise FileExistsError(f'Select a new output directory; {output_dir.name} or {staging.name} already exists.')

    from experiment.article1_g_final.common import SCORE_MS

    if SCORE_MS != DURATION_MS - SCORE_START_MS:
        raise ValueError('The protocol and Article 1 scorer select different late windows.')
    hashes = input_hashes()
    jobs = [(point, seed, conditions) for point, conditions in plan(stage).items() for seed in SEEDS]
    staging.mkdir(parents=True)
    paths = ('runs.csv', 'cycles.csv', 'traces.csv')
    with ExitStack() as stack:
        files = [stack.enter_context((staging / name).open('w', encoding='utf-8', newline='')) for name in paths]
        outputs = [csv.DictWriter(file, fieldnames=fields) for file, fields in zip(files, (RUN_FIELDS, CYCLE_FIELDS, TRACE_FIELDS))]
        for writer in outputs:
            writer.writeheader()
        batches = map(run_point, jobs)
        if workers > 1:
            pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers))
            batches = pool.map(run_point, jobs)
        for done, batch in enumerate(batches, 1):
            for writer, rows in zip(outputs, batch):
                writer.writerows(rows)
            if done % 10 == 0 or done == len(jobs):
                for file in files:
                    file.flush()
                print(f'{done}/{len(jobs)} point/seed tasks complete', flush=True)
    manifest = protocol_metadata(stage)
    manifest.update({
        'source_sha256': hashes, 'surface_rng_seed_prefix': SURFACE_SEED_SALT,
        'python': sys.version.split()[0], 'outputs': list(paths), 'status': 'complete',
        'trace_onset_window_ms': [-TRACE_BEFORE_MS, TRACE_AFTER_MS],
        'cycle_windows': ('Complete cycles after step onset or pulse removal. Cycles starting in the '
                          'first 400 ms are flagged. The final 400 ms are excluded.'),
    })
    (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    if output_dir.exists():
        raise FileExistsError(f'The output appeared while the study was running: {output_dir}')
    staging.rename(output_dir)
    print(output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('representatives', 'map', 'all'), default='all')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='List the plan without importing the simulator or writing outputs.')
    modes.add_argument('--check-baseline', action='store_true', help='Run only the unloaded solver parity checks.')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.dry_run:
        specifications = plan(args.stage)
        rows = list(chain.from_iterable(specifications.values()))
        print(f'{args.stage}: {len(specifications)} current pairs, {N_SEEDS} seeds per pair, '
              f'{len(rows) * N_SEEDS} planned simulations including unloaded controls.')
        for (jf, je), entries in specifications.items():
            conditions = ', '.join(condition.id for condition, _ in entries)
            print(f'({jf}, {je}) {len(entries)} conditions: {conditions}')
        return
    if args.check_baseline:
        check_baseline()
        return
    if args.output_dir is None:
        parser.error('--output-dir is required for a study run')
    write_study(args.stage, args.output_dir, args.workers)


if __name__ == '__main__':
    main()
