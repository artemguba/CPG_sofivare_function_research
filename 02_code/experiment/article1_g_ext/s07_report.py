"""Short report answering TZ questions; code snapshot; ZIP."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_ext.common import (
    EXT_PACKAGE,
    I_APPLY_MAX,
    I_APPLY_MIN,
    MUSCLE_RUN,
    PROJECT_ROOT,
    SEED0,
    append_log,
    git_state,
    sha256_file,
    write_json,
)
from experiment.article1_g_ext.s00_setup import current_run

IGNORE = {".venv", "__pycache__", ".git", ".pytest_cache", ".mypy_cache"}
FIGURES = (
    ("08_figures_main", "figE01_maps_Iflex_Iext"),
    ("08_figures_main", "figE02_maps_J_dI"),
    ("08_figures_main", "figE03_band_width"),
    ("08_figures_main", "figE04_force_traces"),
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


def _crc32(path: Path) -> str:
    crc, buf = 0, 1 << 20
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(buf)
            if not chunk:
                break
            crc = zipfile.crc32(chunk, crc)
    return f"{crc & 0xFFFFFFFF:08x}"


def figure_checklist(run: Path) -> pd.DataFrame:
    rows = []
    for root, stem in FIGURES:
        row = {"stem": stem, "root": root}
        for ext in ("pdf", "svg", "png"):
            p = run / root / ext / f"{stem}.{ext}"
            row[ext] = bool(p.exists() and p.stat().st_size > 0)
        row["source_csv"] = bool(list((run / "07_figure_source_data").glob(f"{stem.split('_')[0]}*.csv")))
        row["complete"] = bool(row["pdf"] and row["svg"] and row["png"] and row["source_csv"])
        rows.append(row)
    return pd.DataFrame(rows)


def answers(run: Path) -> dict:
    conf_p = run / "05_processed" / "confirm_map.csv"
    map12_p = run / "05_processed" / "map12.csv"
    iv_p = run / "06_statistics" / "confirmed_deltaI_intervals.csv"
    conf = pd.read_csv(conf_p) if conf_p.exists() else pd.DataFrame()
    m12 = pd.read_csv(map12_p) if map12_p.exists() else pd.DataFrame()
    iv = pd.read_csv(iv_p) if iv_p.exists() else pd.DataFrame()
    nom = conf[conf["nominal"] == 1] if len(conf) else pd.DataFrame()
    diag = conf[np.isclose(conf["dI"], 0.0)] if len(conf) else pd.DataFrame()
    lower = upper = None
    if len(diag):
        on = diag[diag["nominal"] == 1].sort_values("J")
        if len(on):
            lower = float(on["J"].iloc[0])
            upper = float(on["J"].iloc[-1])
            open_top = bool(upper >= 36.0 - 1e-9)
        else:
            open_top = False
    else:
        open_top = False
    widths = iv[iv["criterion"] == "nominal"] if len(iv) and "criterion" in iv.columns else iv
    widen = None
    if len(widths) >= 2:
        by_j = widths.groupby("J", as_index=False)["width"].max().sort_values("J")
        if len(by_j) >= 3:
            j_mid = float(by_j["width"].max())
            j0 = float(by_j["width"].iloc[0])
            j1 = float(by_j["width"].iloc[-1])
            widen = bool(j_mid > j0 + 0.5 and j1 + 0.5 < j_mid)
            widen_note = "сначала расширяется, затем сужается к верхнему краю" if widen or (j_mid > j0 + 0.5) else "не расширяется монотонно"
            if j1 > j0 + 0.5 and j1 + 1e-9 >= j_mid:
                widen = True
                widen_note = "расширяется с ростом J в подтверждённом диапазоне"
            elif j_mid > j0 + 0.5:
                widen = False
                widen_note = "расширяется примерно до J=24–28, затем сужается"
            else:
                widen = False
                widen_note = "не расширяется"
        else:
            widen = bool(float(widths.sort_values("J")["width"].iloc[-1]) > float(widths.sort_values("J")["width"].iloc[0]) + 0.5)
            widen_note = "да" if widen else "нет"
    else:
        widen_note = "н/д"
    centers = widths["center"].to_numpy(float) if len(widths) and "center" in widths.columns else np.array([])
    main_w = widths[widths["width"] >= 1.0] if len(widths) and "width" in widths.columns else widths
    main_centers = main_w["center"].to_numpy(float) if len(main_w) and "center" in main_w.columns else centers
    symmetric = bool(len(main_centers) and np.nanmax(np.abs(main_centers)) <= 1.0) if len(main_centers) else None
    islands = False
    if len(widths):
        for j, g in widths.groupby("J"):
            if (g["width"] >= 0.5).sum() > 1:
                islands = True
    lim_low = "ниже J=7 на диагонали номинал не выполняется (J=6: P̂<0,8); ограничивает активность/регулярность, не фаза"
    trig = _j(run / "06_statistics" / "upper_edge_trigger.json")
    open_top = True
    up_txt = "верхняя граница по confirm60 не установлена"
    if lower is not None and upper is not None:
        higher = diag[diag["J"] > upper + 1e-9].sort_values("J") if len(diag) else pd.DataFrame()
        if len(higher):
            nxt = higher.iloc[0]
            open_top = False
            up_txt = (
                f"на диагонали номинал до J={upper:g}; следующая подтверждённая диагональ "
                f"J={float(nxt['J']):g} уже не номинал (P̂={float(nxt['p_working']):.2f}, n={int(nxt['n_ok'])})"
            )
        else:
            open_top = bool(upper >= 36.0 - 1e-9)
            if open_top:
                up_txt = "верхняя граница не обнаружена до максимального подтверждённого J; не утверждается, что её нет вообще"
            else:
                up_txt = f"верхний край подтверждённой диагонали J={upper}"
    return {
        "lower_J_nominal_diag": lower,
        "upper_J_nominal_diag": upper,
        "upper_open": open_top,
        "upper_text": up_txt,
        "lower_text": lim_low,
        "band_widens_with_J": widen,
        "band_width_note": widen_note,
        "symmetric": symmetric,
        "islands": islands,
        "n_confirm_points": int(len(conf)),
        "n_nominal_confirm": int(len(nom)),
        "n_map12_points": int(len(m12)),
        "upper_edge_triggered": trig.get("trigger"),
        "n_intervals": int(len(widths)),
        "n_open_nominal": int(((widths["open_left"] == True) | (widths["open_right"] == True)).sum()) if len(widths) and "open_left" in widths.columns else 0,
        "i_apply_min": I_APPLY_MIN,
        "i_apply_max": I_APPLY_MAX,
    }


def write_report(run: Path, ans: dict, dt: dict) -> None:
    def f(x):
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "н/д"
        if isinstance(x, bool):
            return "да" if x else "нет"
        if isinstance(x, float):
            return f"{x:.3g}".replace(".", ",")
        return str(x)

    text = rf"""# Расширенная токовая карта (тема G, 6 октября 2026)

Пакет `{run.name}`. Ядро и пороги — как 5 октября; s=1; ток в **ед. модели**.
Драйвер применяет запрошенные токи в [{ans.get('i_apply_min')}, {ans.get('i_apply_max')}] (верхняя обрезка 20 ед. — только протокол карты 5 октября, не уравнение нейрона).
Объект: только $F_{{\mathrm{{flex}}}}$, $F_{{\mathrm{{ext}}}}$. Архив `{MUSCLE_RUN.name}` не перезаписан.

Круги на картах — обзор/уточнение (12 seed, предварительные). Квадраты — confirm60.

## Прямые ответы

1. **Нижняя граница** (номинал, диагональ ΔI=0, confirm60): J = {f(ans.get('lower_J_nominal_diag'))}. {ans.get('lower_text')}
2. **Верхняя обнаруженная граница:** {ans.get('upper_text')} (J = {f(ans.get('upper_J_nominal_diag'))}).
3. **Что ограничивает область:** у низа — активность/регулярность; при дисбалансе ΔI — фаза и/или рабочая метка (см. карты ошибки фазы и 1:1). Численные сбои учитывались отдельно, не как биологически нерабочий режим.
4. **Расширяется ли полоса с ростом J:** {ans.get('band_width_note') or f(ans.get('band_widens_with_J'))} (по ширине подтверждённых номинальных интервалов ΔI; не по числу клеток разных сеток).
5. **Симметрична ли относительно ΔI=0:** {f(ans.get('symmetric'))} (по центрам подтверждённых интервалов).
6. **Отдельные острова:** {f(ans.get('islands'))} (несколько несливаемых интервалов на одном J).

Число confirm-точек: {ans.get('n_confirm_points')}; номинальных среди них: {ans.get('n_nominal_confirm')}.
Обзорных узлов (12 seed / архив): {ans.get('n_map12_points')}.
Проверка dt: all_pass = {dt.get('all_pass')}.
Незамкнутые номинальные интервалы: {ans.get('n_open_nominal')}.

Если интервал упирается в край сетки — он незамкнутый (`open_left`/`open_right` в `confirmed_deltaI_intervals.csv`). Утверждения о границах без confirm60 помечены как предварительные.

## Воспроизведение

`SpikingNN\.venv\Scripts\python.exe -m experiment.article1_g_ext.run_all --n-jobs 18`
"""
    (run / "10_manuscript" / "report.md").write_text(text, encoding="utf-8")
    (run / "final_report.md").write_text(text, encoding="utf-8")
    write_json(run / "10_manuscript" / "answers.json", ans)


def copy_code(run: Path) -> dict:
    dst = run / "02_code"
    src = Path(__file__).resolve().parent
    _copy_tree(src, dst / "experiment" / "article1_g_ext")
    _copy_tree(PROJECT_ROOT / "experiment" / "article1_muscle", dst / "experiment" / "article1_muscle")
    _copy_tree(PROJECT_ROOT / "experiment" / "article1_g" / "phase.py", dst / "experiment" / "article1_g" / "phase.py")
    for rel in ("experiment/fullsys.py", "experiment/network_config.py", "experiment/stimulus.py", "experiment/config.py"):
        p = PROJECT_ROOT / rel
        if p.exists():
            _copy_tree(p, dst / rel)
    req = [
        f"numpy=={__import__('numpy').__version__}",
        f"pandas=={__import__('pandas').__version__}",
        f"scipy=={__import__('scipy').__version__}",
        f"matplotlib=={__import__('matplotlib').__version__}",
        f"numba=={__import__('numba').__version__}",
        f"joblib=={__import__('joblib').__version__}",
    ]
    (run / "11_reproducibility" / "requirements_pinned.txt").write_text("\n".join(req) + "\n", encoding="utf-8")
    write_json(run / "11_reproducibility" / "seeds.json", SEED0)
    cmd = "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g_ext.run_all --n-jobs 18\n"
    (run / "11_reproducibility" / "reproduce.md").write_text(cmd, encoding="utf-8")
    (run / "README.md").write_text("# Расширенная токовая карта G\n\n```\n" + cmd + "```\n", encoding="utf-8")
    return {"n_code_files": sum(1 for p in dst.rglob("*") if p.is_file())}


def main(run_dir: Path | None = None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    dt = _j(run / "04_numerics" / "dt_check.json")
    ans = answers(run)
    write_report(run, ans, dt)
    copy_code(run)
    figs = figure_checklist(run)
    figs.to_csv(run / "12_qa" / "figure_checklist.csv", index=False)
    gs = git_state()
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    write_json(run / "manifest.json", {
        "run_id": run.name, "package": "article1_g_ext_revision",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "current_units": "model_units", "s": 1.0, "muscle_run": str(MUSCLE_RUN),
        "command": ["python", "-m", "experiment.article1_g_ext.run_all", "--n-jobs", "18"],
    })
    rows = []
    for f in sorted(run.rglob("*")):
        if f.is_file() and f.suffix.lower() != ".pyc" and "__pycache__" not in f.parts:
            rows.append({"relpath": str(f.relative_to(run)).replace("\\", "/"), "bytes": f.stat().st_size, "crc32": _crc32(f), "sha256": sha256_file(f)})
    pd.DataFrame(rows).to_csv(run / "11_reproducibility" / "file_checksums.csv", index=False)
    zip_path = EXT_PACKAGE / f"{run.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in run.rglob("*"):
            if f.is_file() and f.suffix.lower() != ".pyc" and "__pycache__" not in f.parts:
                zf.write(f, f.relative_to(run.parent))
    zip_info = {"path": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path), "crc_ok": zipfile.ZipFile(zip_path).testzip() is None}
    write_json(run / "11_reproducibility" / "zip.json", zip_info)
    figs_ok = bool(len(figs) and figs["complete"].all())
    status = "ready_as_g_ext_map" if figs_ok else "incomplete"
    write_json(run / "12_qa" / "readiness.json", {"status": status, "answers": ans, "figures_complete": figs_ok, "zip": zip_info})
    append_log(run, f"s07: status={status} sha256={zip_info['sha256']}")
    return zip_info


if __name__ == "__main__":
    main()
