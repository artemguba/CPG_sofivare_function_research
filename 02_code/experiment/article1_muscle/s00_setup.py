"""Create the versioned package, freeze the plan copy, audit archive inputs (read-only)."""
from __future__ import annotations

import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from experiment.article1_muscle.common import (
    ARCHIVE_RUN,
    ARCHIVE_ZIP,
    PACKAGE_ROOT,
    PLAN_PATH,
    PROJECT_ROOT,
    append_log,
    environment,
    git_state,
    log_deviation,
    make_run_dir,
    sha256_file,
    wilson_ci,
    write_json,
)

CURRENT = PACKAGE_ROOT / "CURRENT_RUN.txt"
MANUSCRIPT = PROJECT_ROOT / "Три_раздела_Результаты_для_статей.md"

PLANNED_DEVIATIONS = [
    "До создания пакета (после заморозки плана) выполнен разведочный просмотр численной схемы: 10 прогонов в (14,14) пА "
    "(legacy/fixed × 5 dt) и 6 seed × 5 dt схемы fixed; пороги, окна и правила не изменялись.",
    "Сходимость (план §1.6): число seed увеличено с 24 до 96 на точку и шаг. Причина установлена до расчёта: при p≈0,5 и n=24 "
    "95% ДИ разности долей ≈ ±0,28 и не может уложиться в заранее заданные ±0,20 независимо от сходимости. Пороги не менялись.",
    "Сходимость (план §1.6): добавлен шаг dt = 0,00625 мс как дополнительная проверка эталона 0,0125 мс (ТЗ §2: «уменьшая dt "
    "дальше при необходимости»). Эталон правила выбора оставлен 0,0125 мс; сравнение с 0,00625 отчитывается дополнительно.",
]


def current_run() -> Path:
    return Path(CURRENT.read_text(encoding="utf-8").strip())


def audit_archive(run: Path) -> dict:
    proc = ARCHIVE_RUN / "05_processed"
    out: dict = {"archive_run": str(ARCHIVE_RUN), "archive_zip": str(ARCHIVE_ZIP)}
    if ARCHIVE_ZIP.exists():
        out["archive_zip_sha256"] = sha256_file(ARCHIVE_ZIP)
        with zipfile.ZipFile(ARCHIVE_ZIP) as zf:
            bad = zf.testzip()
            out["archive_zip_crc_ok"] = bad is None
            out["archive_zip_n_files"] = len(zf.namelist())
    if MANUSCRIPT.exists():
        out["source_manuscript_sha256"] = sha256_file(MANUSCRIPT)
    sm = pd.read_csv(proc / "static_map.csv")
    out["static_map_n_points"] = int(len(sm))
    out["static_map_nominal_p_muscle_ge_0_8"] = int((sm["p_muscle"] >= 0.8).sum())
    out["static_map_strict_p_muscle_ci_low_ge_0_8"] = int((sm["p_muscle_ci_low"] >= 0.8).sum())
    r = sm[(sm["i_flex"] == 14.0) & (sm["i_ext"] == 14.0)].iloc[0]
    out["point_14_14"] = {"n_valid": int(r["n_valid"]), "p_muscle": float(r["p_muscle"]), "k_muscle": int(round(r["p_muscle"] * r["n_valid"]))}
    on = pd.read_csv(proc / "onset.csv", low_memory=False)
    g = on.groupby("i_stim")["muscle_working"].agg(["sum", "count"]).reset_index()
    out["onset_muscle"] = [{"i_pA": float(a), "k": int(b), "n": int(c)} for a, b, c in g.itertuples(index=False)]
    ps = pd.read_csv(proc / "param_sensitivity.csv", low_memory=False)
    if "dt_ms" in ps.columns:
        g = ps.groupby("dt_ms").agg(k=("muscle_working", "sum"), n=("muscle_working", "count"), amp=("muscle_amp_flex", "mean"), f=("muscle_freq_hz", "mean")).reset_index()
        out["param_sensitivity_dt"] = g.to_dict(orient="records")
    lo, hi = wilson_ci(out["point_14_14"]["k_muscle"], out["point_14_14"]["n_valid"])
    out["point_14_14"]["wilson"] = [lo, hi]
    out["checks"] = {
        "103_of_441": out["static_map_nominal_p_muscle_ge_0_8"] == 103 and out["static_map_n_points"] == 441,
        "91_strict": out["static_map_strict_p_muscle_ci_low_ge_0_8"] == 91,
        "14_14_48_of_52": out["point_14_14"]["k_muscle"] == 48 and out["point_14_14"]["n_valid"] == 52,
    }
    write_json(run / "00_input_audit" / "archive_audit.json", out)
    return out


def main() -> Path:
    gs = git_state()
    run = make_run_dir(gs["commit"])
    CURRENT.parent.mkdir(parents=True, exist_ok=True)
    CURRENT.write_text(str(run), encoding="utf-8")
    plan_dst = run / "01_frozen_plan" / PLAN_PATH.name
    shutil.copy2(PLAN_PATH, plan_dst)
    write_json(
        run / "01_frozen_plan" / "plan_freeze.json",
        {
            "plan_file": PLAN_PATH.name,
            "sha256": sha256_file(plan_dst),
            "plan_mtime_utc": datetime.fromtimestamp(PLAN_PATH.stat().st_mtime, timezone.utc).isoformat(),
            "copied_utc": datetime.now(timezone.utc).isoformat(),
            "note": "План записан до любых новых симуляций; копия в пакете неизменна, отклонения — в deviations_log.md.",
        },
    )
    for d in PLANNED_DEVIATIONS:
        log_deviation(run, d)
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    environment(run)
    a = audit_archive(run)
    append_log(run, f"setup: run={run.name}; archive checks={a['checks']}; onset={a['onset_muscle']}; dt={a.get('param_sensitivity_dt')}")
    return run


if __name__ == "__main__":
    main()
