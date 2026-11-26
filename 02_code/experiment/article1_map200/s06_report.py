"""Short report + code snapshot. Traces stay on disk; ZIP excludes traces/ to cap RAM/disk."""
from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_map200.common import (
    CURRENT,
    I_APPLY_MAX,
    I_APPLY_MIN,
    MUSCLE_RUN,
    PKG,
    PROJECT_ROOT,
    SEED0,
    append_log,
    git_state,
    sha256_file,
    write_json,
)
from experiment.article1_map200.s00_setup import current_run

IGNORE = {".venv", "__pycache__", ".git", "traces"}
FIGURES = (
    "figC01_coverage",
    "figC02_maps_0_200",
    "figC03_maps_0_80",
    "figC04_force_traces",
)


def _j(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return

    def ignore(directory, names):
        return [n for n in names if n in IGNORE or n.endswith(".pyc")]

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=ignore)


def answers(run: Path) -> dict:
    cur = _j(run / "04_numerics" / "current_delivery.json")
    conv = _j(run / "04_numerics" / "dt_convergence.json")
    cmp = _j(run / "03_tests" / "comparability_gext.json")
    conf = pd.read_csv(run / "05_processed" / "confirm_map.csv") if (run / "05_processed" / "confirm_map.csv").exists() else pd.DataFrame()
    wall = pd.read_csv(run / "05_processed" / "map_all.csv") if (run / "05_processed" / "map_all.csv").exists() else pd.DataFrame()
    n_num = int(wall["n_numeric_fail"].sum()) if len(wall) and "n_numeric_fail" in wall.columns else 0
    n_out = int((wall["n_freq_outside"] > 0).sum()) if len(wall) and "n_freq_outside" in wall.columns else 0
    meas = int(len(wall))
    return {
        "current_pass": cur.get("pass"),
        "i_apply_min": I_APPLY_MIN,
        "i_apply_max": I_APPLY_MAX,
        "dt_all_pass": conv.get("all_pass"),
        "dt_n_fail": conv.get("n_fail"),
        "reuse_443": cmp.get("reuse_archive_confirm60"),
        "n_measured_pairs": meas,
        "n_confirm_points": int(len(conf)),
        "n_nominal_confirm": int((conf["nominal"] == 1).sum()) if len(conf) else 0,
        "n_numeric_fail_rows": n_num,
        "n_points_freq_outside": n_out,
        "coverage_note": "белое на картах = не измерено; выводы о узких областях только в пределах сетки",
    }


def write_report(run: Path, ans: dict) -> None:
    text = f"""# Карта мышечных режимов 0–200 (статья 1)

Пакет `{run.name}`. Пороги `muscle_working` как 5 октября; s=1; ток в ед. модели.
Драйвер: i_min={ans.get('i_apply_min')}, i_max={ans.get('i_apply_max')} (значения до 200 подаются в ядро).
Архивы 5 и 6 октября не перезаписаны.

## Проверки

- Подача тока 0/80/100/150/200: **{'да' if ans.get('current_pass') else 'нет'}**
- Сходимость dt 0,025 / 0,0125 / 0,00625: all_pass={ans.get('dt_all_pass')} (нарушений: {ans.get('dt_n_fail')})
- Повтор 443 confirm60: reuse={ans.get('reuse_443')}
- Численные сбои (сумма по точкам): {ans.get('n_numeric_fail_rows')} — не равны отсутствию ритма
- Точки с частотой вне 1–10 Гц (флаг): {ans.get('n_points_freq_outside')}

Рассчитано пар: {ans.get('n_measured_pairs')}. Confirm-точек: {ans.get('n_confirm_points')} (номинал: {ans.get('n_nominal_confirm')}).
{ans.get('coverage_note')}

Круги — обзор/уточнение; квадраты — confirm60. Серый — неопределимая фаза; крест — numeric_fail; белый фон — не измерено.

## Воспроизведение

`SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_map200.run_all --n-jobs 12`
"""
    (run / "10_manuscript" / "report.md").write_text(text, encoding="utf-8")
    (run / "final_report.md").write_text(text, encoding="utf-8")
    write_json(run / "10_manuscript" / "answers.json", ans)


def main(run_dir: Path | None = None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    ans = answers(run)
    write_report(run, ans)
    dst = run / "02_code"
    _copy_tree(Path(__file__).resolve().parent, dst / "experiment" / "article1_map200")
    _copy_tree(PROJECT_ROOT / "experiment" / "article1_muscle", dst / "experiment" / "article1_muscle")
    cmd = "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_map200.run_all --n-jobs 12\n"
    (run / "11_reproducibility" / "reproduce.md").write_text(cmd, encoding="utf-8")
    (run / "README.md").write_text("# Карта 0–200\n\n```\n" + cmd + "```\n", encoding="utf-8")
    write_json(run / "11_reproducibility" / "seeds.json", SEED0)
    write_json(run / "manifest.json", {
        "run_id": run.name, "package": "article1_map200_revision",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "i_max": I_APPLY_MAX, "muscle_run": str(MUSCLE_RUN),
    })
    figs = []
    for stem in FIGURES:
        row = {"stem": stem}
        for ext in ("pdf", "svg", "png"):
            p = run / "08_figures_main" / ext / f"{stem}.{ext}"
            row[ext] = bool(p.exists() and p.stat().st_size > 0)
        row["complete"] = bool(row["pdf"] and row["svg"] and row["png"])
        figs.append(row)
    pd.DataFrame(figs).to_csv(run / "12_qa" / "figure_checklist.csv", index=False)
    zip_path = PKG / f"{run.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in run.rglob("*"):
            if not f.is_file() or f.suffix.lower() == ".pyc" or "traces" in f.parts or "__pycache__" in f.parts:
                continue
            zf.write(f, f.relative_to(run.parent))
    zip_info = {"path": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path)}
    write_json(run / "11_reproducibility" / "zip.json", zip_info)
    status = "ready_as_map200" if all(r["complete"] for r in figs) else "incomplete"
    write_json(run / "12_qa" / "readiness.json", {"status": status, "answers": ans, "zip": zip_info})
    append_log(run, f"s06: status={status} sha256={zip_info['sha256']}")
    return zip_info


if __name__ == "__main__":
    main()
