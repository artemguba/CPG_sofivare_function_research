"""Versioned G-ext package; freeze plan; do not overwrite prior archives."""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_ext.common import (
    EXT_CURRENT,
    EXT_PACKAGE,
    EXT_PLAN_PATH,
    EXT_SUBDIRS,
    MUSCLE_RUN,
    git_state,
    sha256_file,
    write_json,
)
from experiment.article1_muscle.common import append_log, environment


def current_run() -> Path:
    return Path(EXT_CURRENT.read_text(encoding="utf-8").strip())


def make_run(tag: str | None = None) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = EXT_PACKAGE / f"{stamp}_{(tag or 'nogit')[:12]}"
    for name in EXT_SUBDIRS:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def main() -> Path:
    gs = git_state()
    run = make_run(gs.get("commit"))
    EXT_PACKAGE.mkdir(parents=True, exist_ok=True)
    EXT_CURRENT.write_text(str(run), encoding="utf-8")
    dst = run / "01_frozen_plan" / EXT_PLAN_PATH.name
    shutil.copy2(EXT_PLAN_PATH, dst)
    write_json(
        run / "01_frozen_plan" / "plan_freeze.json",
        {
            "plan_file": EXT_PLAN_PATH.name,
            "sha256": sha256_file(dst),
            "copied_utc": datetime.now(timezone.utc).isoformat(),
            "muscle_run": str(MUSCLE_RUN),
            "note": "План расширенной токовой карты записан до новых симуляций.",
        },
    )
    (run / "01_frozen_plan" / "deviations_log.md").write_text(
        "# Deviations from G-ext frozen plan\n\n"
        "- Драйвер `currents_at` статьи 5 октября обрезал ток до [0, 20]. Это граница прежнего протокола, "
        "не уравнение нейрона. Для ТЗ G-ext верхняя обрезка драйвера поднята до 80 (`i_min=0`, `i_max=80`) "
        "при неизменном ядре; воспроизведение точек ≤20 остаётся с обрезкой по умолчанию (точки внутри [0, 20]). "
        "Пакет `20261006_190306_b6e22e42d245` отклонён: токи >20 там не подавались.\n"
        "- Продолжение сечений ΔI: до 40 шагов на сторону (до границы режима или края области ≤60), а не искусственный потолок 8 шагов.\n",
        encoding="utf-8",
    )
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    environment(run)
    write_json(
        run / "00_input_audit" / "muscle_package.json",
        {"muscle_run": str(MUSCLE_RUN), "exists": MUSCLE_RUN.exists(), "map_runs": str(MUSCLE_RUN / "raw" / "map_runs.csv")},
    )
    append_log(run, f"G-ext setup: run={run.name}")
    return run


if __name__ == "__main__":
    main()
