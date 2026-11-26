"""Fixed design for the Article 1 terrain study. Importable without the simulator."""

from dataclasses import asdict, dataclass
from itertools import product


DT_MS = 0.0125
RECORD_MS = 1
ONSET_MS = 5000
DURATION_MS = 12000
SCORE_START_MS = 7000
PULSE_MS = 50
N_SEEDS = 20
SEEDS = tuple(range(N_SEEDS))

POINT_LABELS = {
    (20, 20): 'Близкое к противофазному',
    (36, 36): 'Близкое к противофазному',
    (42, 42): 'Смешанный узел',
    (120, 120): 'Высокое перекрытие',
    (190, 50): 'Смещённые пики',
    (5, 20): 'Нерегулярный выход',
}
REPRESENTATIVES = tuple(POINT_LABELS)
SPECIAL_POINTS = ((36, 36), (42, 42))
MAP_LEVELS = (34, 36, 38, 40, 42)
MAP_POINTS = tuple(product(MAP_LEVELS, repeat=2))

CLASS_NAMES = ('inactive', 'unilateral', 'irregular', 'high_overlap', 'antiphase_peaks', 'shifted_peaks')
SINE_AMPLITUDES = (0.01, 0.05, 0.10)
SINE_PERIODS_MS = (120, 150, 200, 500)
STEP_AMPLITUDES = (0.05, 0.10, 0.25)
PULSE_PHASES = (0.25, 0.75)
OU_SIGMAS = (0.01, 0.02, 0.04)
OU_TAUS_MS = (20, 100, 250)
SAND_DAMPING = 0.03


@dataclass(frozen=True)
class Condition:
    id: str
    family: str
    amplitude_nm: float = 0.0
    period_ms: int | None = None
    sigma_nm: float = 0.0
    tau_ms: int | None = None
    phase: float | None = None
    damping: float = 0.0


def _level(value):
    return f'{round(value * 100):02d}'


CONTROL = Condition('control', 'control')
SINE_CONDITIONS = tuple(
    Condition(f'sine_a{_level(a)}_t{period}', 'sine', amplitude_nm=a, period_ms=period)
    for a, period in product(SINE_AMPLITUDES, SINE_PERIODS_MS)
)
STEP_CONDITIONS = tuple(
    Condition(f'step_a{_level(a)}', 'step', amplitude_nm=a) for a in STEP_AMPLITUDES
)
NOISE_CONDITIONS = tuple(
    Condition(f'noise_s{_level(sd)}_tau{tau}', 'noise', sigma_nm=sd, tau_ms=tau)
    for sd, tau in product(OU_SIGMAS, OU_TAUS_MS)
)
PULSE_CONDITIONS = tuple(
    Condition(f'pulse_a{_level(a)}_p{_level(phase)}', 'pulse', amplitude_nm=a, phase=phase)
    for a, phase in product(STEP_AMPLITUDES, PULSE_PHASES)
)
DAMPING_CONDITIONS = (
    Condition('damping_only', 'noise', damping=SAND_DAMPING),
    Condition('damping_plus_noise', 'noise', sigma_nm=0.04, tau_ms=100, damping=SAND_DAMPING),
)
REPRESENTATIVE_CONDITIONS = (CONTROL, *SINE_CONDITIONS, *STEP_CONDITIONS, *NOISE_CONDITIONS)
MAP_CONDITIONS = (
    next(c for c in SINE_CONDITIONS if c.amplitude_nm == 0.10 and c.period_ms == 150),
    STEP_CONDITIONS[-1],
    next(c for c in NOISE_CONDITIONS if c.sigma_nm == 0.04 and c.tau_ms == 100),
)


def plan(stage):
    """Return each point and condition once, with the stages that will use it."""
    if stage not in ('representatives', 'map', 'all'):
        raise ValueError(f'Unknown stage: {stage}')
    points = {}
    if stage in ('representatives', 'all'):
        for point in REPRESENTATIVES:
            conditions = REPRESENTATIVE_CONDITIONS
            if point in SPECIAL_POINTS:
                conditions += (*PULSE_CONDITIONS, *DAMPING_CONDITIONS)
            points[point] = {c: ('representatives',) for c in conditions}
    if stage in ('map', 'all'):
        for point in MAP_POINTS:
            entries = points.setdefault(point, {})
            for condition in (CONTROL, *MAP_CONDITIONS):
                entries[condition] = (*entries.get(condition, ()), 'map')
    return {point: list(entries.items()) for point, entries in points.items()}


def protocol_metadata(stage):
    points = plan(stage)
    return {
        'protocol_version': 1,
        'stage': stage,
        'integration_step_ms': DT_MS,
        'record_interval_ms': RECORD_MS,
        'duration_ms': DURATION_MS,
        'sustained_onset_ms': ONSET_MS,
        'score_window_ms': [SCORE_START_MS, DURATION_MS],
        'signed_step_multiplier': -1,
        'pulse_duration_ms': PULSE_MS,
        'seeds': list(SEEDS),
        'classes': list(CLASS_NAMES),
        'points': [
            {'jf': jf, 'je': je, 'conditions': [dict(asdict(c), stages=list(stages)) for c, stages in entries]}
            for (jf, je), entries in points.items()
        ],
    }
