"""Paired local maps of joint-load perturbations, using the Article 1 classifier."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import time

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, lfilter

from experiment.article1_g_final.scoring import _lowpass, early_raw, score_static_rec
from experiment.article1_muscle.model import CHUNK_STEPS, DT_REF_MS, NOISE_PERCENT, Segment
from experiment.article1_muscle.model import V_PEAK, currents_at, extract, static
from experiment.article1_muscle.metrics import MIN_PEAK_DIST_MS, PROMINENCE
from experiment.fullsys import build_fullsys
from terrain_kernel import _kernel


GRID = (34, 36, 38, 40, 42)
DT_MS = 0.0125
ONSET_MS = 5000
DURATION_MS = 12000
HERE = Path(__file__).resolve().parent
CHANNELS = ('Ia_F', 'II_F', 'Ib_F', 'Ia_E', 'II_E', 'Ib_E')
CONDITIONS = (
    ('sine_low', 'sine', 0.01, 0.0),
    ('sine_high', 'sine', 0.10, 0.0),
    ('sand_low', 'sand', 0.01, 0.01),
    ('sand_high', 'sand', 0.04, 0.03),
    ('step_low', 'step', 0.10, 0.0),
    ('step_high', 'step', 0.25, 0.0),
)
CHECKS = (('damping_only', 'sand', 0.0, 0.03), ('noise_only', 'sand', 0.04, 0.0))


def simulate(jf, je, seed, torque_ms, damping_ms, duration=DURATION_MS, dt=DT_MS):
    np.random.seed(seed)
    model = extract(build_fullsys(seed=seed, disabled=None, ic_noise_std=0.5))
    params, state = model['params'], model['state']
    inputs = tuple(params[key] for key in ('a', 'b', 'c', 'd', 'W', 'tau', 'Qapp', 'Qaff', 'mus', 'limb'))
    state = tuple(state[key].copy() for key in ('V', 'U', 'Vp', 'Up', 'Isyn', 'out', 'mus_state', 'qw', 'aff'))
    rec_every = round(1 / dt)
    n_steps = round(duration / dt)
    chunk = max(rec_every, (CHUNK_STEPS // rec_every) * rec_every)
    pulse = V_PEAK * DT_REF_MS / dt
    scale = np.sqrt(DT_REF_MS / dt)
    segments = [Segment(0.0, duration, jf, jf, je, je)]
    parts = []
    for start in range(0, n_steps, chunk):
        n = min(chunk, n_steps - start)
        samples = start + np.arange(n)
        z = np.random.normal(size=(n, 2))
        i_f, i_e = currents_at(segments, samples * dt, i_min=0.0, i_max=250.0)
        nf = i_f + np.maximum(np.abs(i_f), 1.0) * NOISE_PERCENT * scale * z[:, 0]
        ne = i_e + np.maximum(np.abs(i_e), 1.0) * NOISE_PERCENT * scale * z[:, 1]
        ms = samples // rec_every
        parts.append(_kernel(dt, pulse, nf, ne, torque_ms[ms], damping_ms[ms], rec_every, *inputs, *state))
    names = ('F_flex', 'F_ext', 'q', 'omega', 'torque', 'afferents')
    rec = {key: np.concatenate(xs) for key, xs in zip(names, zip(*parts))}
    rec['t_ms'] = (np.arange(len(rec['F_flex'])) + 1) * rec_every * dt
    return rec, params['Qaff']


def baseline_peaks(rec):
    force = rec['F_flex']
    prominence = PROMINENCE * (np.percentile(force[-5000:], 95) - np.percentile(force[-5000:], 5))
    indices, _ = find_peaks(_lowpass(force, 1000.0), prominence=prominence, distance=MIN_PEAK_DIST_MS)
    return rec['t_ms'][indices]


def step_onset(peaks, phase):
    index = np.searchsorted(peaks, ONSET_MS)
    if index + 1 >= len(peaks):
        return None
    first, second = peaks[index:index + 2]
    return int(round(first + phase * (second - first)))


def waveform(kind, magnitude, damping, onset, direction, noise):
    t = np.arange(DURATION_MS)
    active = t >= onset
    if kind == 'sine':
        applied = magnitude * np.sin(2 * np.pi * 2.0 * (t - onset) / 1000) * active
    elif kind == 'sand':
        applied = magnitude * noise * active
    else:
        applied = -direction * magnitude * (active & (t < onset + 50))
    return applied, damping * active


def scores(rec):
    result = score_static_rec(rec)
    return {key: result.get(key, np.nan) for key in ('atlas_type', 'C', 'freq_hz', 'phase_error_peaks_deg')}


def analyse(base, run, matrix, onset):
    t = run['t_ms']
    for key in ('q', 'omega', 'F_flex', 'F_ext', 'afferents'):
        np.testing.assert_array_equal(run[key][t <= onset], base[key][t <= onset])
    da = run['afferents'] - base['afferents']
    di = da @ matrix.T
    early_mask = (t > onset) & (t <= onset + 100)
    late_mask = t > DURATION_MS - 5000
    metrics = {}
    for label, mask in (('early', early_mask), ('late', late_mask)):
        rms = np.sqrt(np.mean(da[mask] ** 2, axis=0))
        metrics.update({f'{label}_rms_{name}': value for name, value in zip(CHANNELS, rms)})
        metrics[f'{label}_Qaff_rms'] = np.sqrt(np.mean(di[mask] ** 2))
    for tag, record in (('off', base), ('on', run)):
        metrics[f'C400_{tag}'] = early_raw(t, record['F_flex'], record['F_ext'], onset)['early_C']
    metrics['delta_C400'] = metrics['C400_on'] - metrics['C400_off']
    return metrics


def run_point(job):
    jf, je, seed, dt = job
    base, matrix = simulate(jf, je, seed, np.zeros(DURATION_MS), np.zeros(DURATION_MS), dt=dt)
    base_score = scores(base)
    peaks = baseline_peaks(base)
    rng = np.random.default_rng(seed + 10000)
    alpha = np.exp(-1 / 100.0)
    innovations = rng.normal(size=DURATION_MS)
    innovations[0] /= np.sqrt(1 - alpha**2)
    noise = lfilter([np.sqrt(1 - alpha**2)], [1, -alpha], innovations)
    conditions = [(name, kind, size, damp, 0.25) for name, kind, size, damp in CONDITIONS]
    if (jf, je) in ((36, 36), (42, 42)):
        conditions += [(name, kind, size, damp, 0.25) for name, kind, size, damp in CHECKS]
        conditions += [('step_high_late', 'step', 0.25, 0.0, 0.75)]
    records = [dict(jf=jf, je=je, seed=seed, dt=dt, condition='control', **base_score)]
    for name, kind, size, damp, phase in conditions:
        onset = step_onset(peaks, phase) if kind == 'step' else ONSET_MS
        if onset is None:
            continue
        direction = 1.0 if base['omega'][onset - 1] >= 0.0 else -1.0
        torque, damp_profile = waveform(kind, size, damp, onset, direction, noise)
        run, _ = simulate(jf, je, seed, torque, damp_profile, dt=dt)
        run_score = scores(run)
        record = dict(jf=jf, je=je, seed=seed, dt=dt, condition=name, onset_ms=onset, **run_score)
        record.update(analyse(base, run, matrix, onset))
        for field in ('C', 'freq_hz', 'phase_error_peaks_deg'):
            record[f'delta_{field}'] = run_score[field] - base_score[field]
        record['class_changed'] = run_score['atlas_type'] != base_score['atlas_type']
        records.append(record)
        if jf == je == 42 and seed == 0 and dt == DT_MS and name in ('sine_high','sand_high','step_high'):
            mask = (run['t_ms'] >= onset - 40) & (run['t_ms'] <= onset + 400)
            fields = ('F_flex', 'F_ext', 'q', 'omega', 'torque', 'afferents')
            payload = {f'{key}_{tag}': rec[key][mask] for tag, rec in (('on', run), ('off', base)) for key in fields}
            np.savez_compressed(HERE / f'trace_{name}.npz', t_rel_ms=run['t_ms'][mask] - onset, **payload)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    started = time.monotonic()
    zero = np.zeros(1000)
    observed, _ = simulate(36, 36, 0, zero, zero, duration=1000)
    expected = static(36, 36, 0, duration_ms=1000, dt_ms=DT_MS, i_max=250)
    for key in ('F_flex', 'F_ext', 'q'):
        np.testing.assert_array_equal(observed[key], expected[key])
    print('Exact Article 1 agreement at (36,36), seed 0, first second.', flush=True)
    jobs = [(jf, je, seed, DT_MS) for jf in GRID for je in GRID for seed in range(args.seeds)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, records in enumerate(pool.map(run_point, jobs, chunksize=2), 1):
            results.extend(records)
            if (index % 10) == 0 or index == len(jobs):
                pd.DataFrame(results).to_csv(HERE / 'runs.csv', index=False)
                print(f'{index}/{len(jobs)} current/seed pairs, {time.monotonic()-started:.1f}s', flush=True)


if __name__ == '__main__':
    main()
