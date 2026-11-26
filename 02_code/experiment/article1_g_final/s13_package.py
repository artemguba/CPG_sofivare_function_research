"""Manuscript, was-became journal, traces, split zips. Do not touch the 171512 ZIP."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_final.classify import reclassify_frame
from experiment.article1_g_final.common import (
    N_DENSE, N_DT, N_FACT, N_SURVEY, N_SWITCH, PKG, PROJECT_ROOT, SEED_DT0,
    SEED_SURVEY0, SEED_SWITCH0, append_log, git_state, sha256_file, write_json,
)
from experiment.article1_g_final.s00_setup import current_run
from experiment.article1_g_final.s08_reprocess import SRC_NAME
from experiment.article1_g_final.stats import agg_point

CODE_PKGS = (
    "article1_g_final", "article1_muscle", "article1_g_close", "article1_g_ext", "article1_map200",
)
CODE_FILES = ("fullsys.py", "network_config.py", "network_wrapper.py", "rybak2002_data.py", "__init__.py")


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _csv(run: Path, rel: str) -> pd.DataFrame:
    p = run / rel
    return pd.read_csv(p, low_memory=False) if p.exists() else pd.DataFrame()


def _fmt(x, nd=3):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(v):
        return "NA"
    return f"{v:.{nd}f}"


def _link_tree(src: Path, dst: Path) -> int:
    n = 0
    if not src.exists():
        return 0
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            n += 1
            continue
        try:
            os.link(f, out)
        except OSError:
            shutil.copy2(f, out)
        n += 1
    return n


def _zip_write(zf: zipfile.ZipFile, f: Path, arc: str):
    zf.write(f, arc)


def write_manuscript(run: Path) -> None:
    pts = _csv(run, "05_processed/map_points.csv")
    trans = _csv(run, "06_statistics/class_transition_map.csv")
    rest_qa = _j(run / "06_statistics" / "rest_class_qa.json")
    zbug = _j(run / "06_statistics" / "zero_bug_check.json")
    dt = _j(run / "06_statistics" / "dt_choice.json")
    fact = _csv(run, "06_statistics/factorial_2x2_cells.csv")
    fx = _csv(run, "06_statistics/factorial_effects.csv")
    pair = _j(run / "06_statistics" / "factorial_pairing.json")
    sw = _csv(run, "06_statistics/switch_summary.csv")
    synth = _j(run / "03_tests" / "synth_measure.json")
    notes = _j(run / "06_statistics" / "class_transition_notes.json")

    modes = pts["mode_type"].value_counts().to_dict() if len(pts) and "mode_type" in pts else {}
    n_uni_pts = int((pts["mode_type"] == "unilateral").sum()) if len(pts) else 0
    n_inact_pts = int((pts["mode_type"] == "inactive").sum()) if len(pts) else 0

    diag = pts[np.isclose(pts["i_flex"], pts["i_ext"])] if len(pts) else pts
    d34 = diag[(diag["i_flex"] >= 33.5) & (diag["i_flex"] <= 34.5)] if len(diag) else diag
    d46 = diag[(diag["i_flex"] >= 45.5) & (diag["i_flex"] <= 46.5)] if len(diag) else diag
    f34 = _fmt(d34["freq_median"].iloc[0], 2) if len(d34) else "NA"
    f46 = _fmt(d46["freq_median"].iloc[0], 2) if len(d46) else "NA"
    c34 = _fmt(d34["C_median"].iloc[0], 3) if len(d34) else "NA"
    c46 = _fmt(d46["C_median"].iloc[0], 3) if len(d46) else "NA"
    p34 = _fmt(d34["peak_err_median"].iloc[0], 1) if len(d34) else "NA"
    p46 = _fmt(d46["peak_err_median"].iloc[0], 1) if len(d46) else "NA"

    excl = dt.get("excluded_from_boundary") or []
    status = dt.get("status") or {}

    was_became = f"""# Было → стало (пакет 20261013_171512 → {run.name})

Исходный ZIP не изменялся. Повторная обработка таблиц отдельных реализаций; новые симуляции только для dt на диагонали 38–42 (включая 39, 41) и (40,40) на 0.0015625 мс.

## Классы карты

- Было: 22 модальных `inactive`, из них 21 односторонний выход, покой обеих мышц только (0,0).
- Стало: модальный `inactive` = {n_inact_pts} (обе мышцы ниже порога); модальный `unilateral` = {n_uni_pts}.
- Покой не содержит односторонних реализаций: n_unilateral_inside_inactive={rest_qa.get('n_unilateral_inside_inactive')} (приёмка: 0).
- Ошибка `value or np.nan`: n_C=0 {zbug.get('n_C_exact_0')}, n_peak_err=0 {zbug.get('n_peak_err_exact_0')}; смен меток кроме split inactive→unilateral: {zbug.get('n_label_change_not_unilateral_split')}. Нулю не приписывать split unilateral.
- Переходы меток (map): см. `06_statistics/class_transition_map.csv`. Пояснения: {notes.get('map')}
- Синтетические тесты: {synth.get('n_pass')}/{synth.get('n')} all_pass={synth.get('all_pass')} failed={synth.get('failed')}

## Сходимость dt (ключевые точки)

Правило: весь 95% ДИ разности внутри TOL. Не заменяется отсутствием значимого различия.

"""
    for lab, info in sorted(status.items()):
        was_became += (
            f"- {lab}: production 0.0125 vs 0.00625 = {info.get('production_0125_vs_00625')}; "
            f"sensitive={info.get('sensitive_or_unconfirmed')}; pairs={info.get('pairs')}\n"
        )
    was_became += f"\nИсключены из численных утверждений о положении переходного интервала: {excl}\n"
    was_became += f"\n(0,0): {dt.get('rest_00')}\n"

    was_became += "\n## Фактор 2×2 (четыре условия × две ветви, n=100)\n\n"
    if len(fact):
        for rec in fact.to_dict("records"):
            was_became += (
                f"- {rec.get('branch')} {rec.get('condition')} I=({rec.get('i_flex')},{rec.get('i_ext')}) "
                f"n={rec.get('n')} mode={rec.get('mode_type')} "
                f"f={_fmt(rec.get('freq_median'),2)} C={_fmt(rec.get('C_median'),3)} "
                f"peak_err={_fmt(rec.get('peak_err_median'),1)} "
                f"wF={_fmt(rec.get('wflex_median'),1)} wE={_fmt(rec.get('wext_median'),1)}\n"
            )
    was_became += f"\nПарность seed: {pair}\n"
    if len(fx):
        was_became += "Эффекты (независимые интервалы, если pairing отвергнута):\n"
        for rec in fx.to_dict("records"):
            if rec.get("metric") in ("C", "freq", "peak_err") or str(rec.get("contrast", "")).endswith("interaction_C"):
                was_became += (
                    f"- {rec.get('contrast')} {rec.get('metric')}: "
                    f"{_fmt(rec.get('diff'),3)} [{_fmt(rec.get('lo'),3)}, {_fmt(rec.get('hi'),3)}] "
                    f"paired={rec.get('paired')}\n"
                )

    was_became += "\n## Sham / переключения\n\n"
    was_became += "Количественные времена установления и сравнение скоростей направлений удалены (sham (42,42) не прошёл прежнее правило; новое правило не замораживалось).\n"
    if len(sw):
        for rec in sw.to_dict("records"):
            was_became += (
                f"- {rec.get('pair')} {rec.get('from')}→{rec.get('to')} n={rec.get('n')} "
                f"early_C vs sham_end={_fmt(rec.get('early_C_minus_sham_end'),3)} "
                f"[{_fmt(rec.get('early_C_minus_sham_end_lo'),3)}, {_fmt(rec.get('early_C_minus_sham_end_hi'),3)}] "
                f"{rec.get('note')}\n"
            )

    (run / "10_manuscript" / "was_became.md").write_text(was_became, encoding="utf-8")
    (run / "00_input_audit" / "differences_journal.md").write_text(was_became, encoding="utf-8")

    dropped = """# Исключённые выводы и причины

1. Количественные времена установления и различие скоростей направлений переключения. Причина: правило «установления» сработало лишь в меньшинстве независимых sham без переключения при конечном состоянии (42,42); 17/40 для (36,36)→(42,42) не доказывает медленного установления. Новое правило не выбиралось на train, не замораживалось и не испытывалось на sham и синтетических задержках.
2. Рисунок F06 как подтверждение установления. Причина: тот же провал sham.
3. Точное положение границы / бифуркация на диагонали около J=40. Причина: (38,38) и/или (40,40) не имеют подтверждённого рабочего шага 0.0125 мс; (40,40) остаётся чувствительной вплоть до вычислительного лимита. Формулировка — постепенная перестройка на наблюдаемом интервале.
4. Пересечение C=0.25 как смена механизма. Причина: операционный порог классификации, не тест механизма.
5. «Только ток» или «только шум» для асимметричной ветви. Причина: фактор 2×2 показывает сильное изменение выхода при смене средних токов на проверенных умеренных σ; при почти нулевом шуме форма сигналов иная.
6. (4,4) как запуск ритма из покоя. Причина: после исправления класса покоем обеих мышц является (0,0); (4,4) не покой.
7. Влияние фазы переключения по одному непоправленному p. Причина: опыт разведочный; сообщаются размеры эффектов и интервалы без каузального вывода.
8. Объединение факторных условий с одинаковыми токами и разным шумом в одной точке F03. Причина: это не факторный дизайн.
9. PLV как основной показатель качества чередования. Причина: пригоден только при Hilbert-suitable; иначе не определён.
10. Приписывание смены карты inactive→unilateral ошибке обработки нуля. Причина: проверка существующих строк показала, что нули не меняли метки текущей карты; split — отдельное исправление определения покоя.
"""
    (run / "10_manuscript" / "dropped_conclusions.md").write_text(dropped, encoding="utf-8")

    results = f"""# Results (confirmed statements only)

Muscle forces F_F(t) and F_E(t) were scored on the measured (J_F, J_E) grid in model current units. Classes are operational. Continuous metrics (frequency, overlap C, peak antiphase error, pulse widths and duty w/T) are the evidence. PLV is supplementary and is reported only when the Hilbert phase is suitable.

## Map of two currents

After separating rest of both muscles from unilateral activity, the unique measured cell whose modal class is rest of both muscles is (0,0). Other previously modal-inactive cells are unilateral (exactly one muscle above the amplitude threshold). Modal counts among measured cells: {modes}. The rest class contains no unilateral realizations (QA n={rest_qa.get('n_unilateral_inside_inactive')}).

On the measured diagonal from 34 to 46, frequency changes from {f34} Hz to {f46} Hz, C from {c34} to {c46}, and peak antiphase error from {p34}° to {p46}°. These values use the production step 0.0125 ms. Cells whose dt comparison did not place the entire 95% CI of the difference inside the frozen tolerances are marked on Fig. F02 and are not used as a numerical location of a transition. Crossing C=0.25 is an operational class boundary, not a change of mechanism.

## Numerical step

Production recordings use dt=0.0125 ms. Points used for a numerical claim about a transition interval must pass the CI-in-tolerance rule versus 0.00625 ms. Excluded or sensitive: {excl}. For (0,0), frequency, C and phase are undefined in rest; that undefined status is not instability of the both-inactive class, which was compared across steps. No exact boundary or bifurcation is reported. Where a required cell remains sensitive at the compute limit (0.0015625 ms for (40,40)), the cell is marked undefined and the diagonal is described as a gradual restructure on the observed interval.

## Current × noise (2×2)

On each asymmetric branch, four conditions with n=100 independent runs were analysed separately by stage: (I_old, σ_old), (I_new, σ_old), (I_old, σ_new), (I_new, σ_new). At the checked moderate noise levels, changing mean currents changes muscle output strongly (frequency, C, peak error, widths; see factorial_effects.csv). Changing the noise vector at fixed currents has a smaller effect in the same tables. Zero and near-zero noise controls produce a different waveform and are not pooled with the four conditions. Same-seed pairing was checked and {('was not used' if (isinstance(pair, list) and pair and not pair[0].get('use_paired')) else 'is reported in factorial_pairing.json')}; intervals are independent unless pairing is justified. The result is joint: neither current alone nor noise alone.

## Switches

Quantitative settle times are not reported. After a current switch, raw forces in 0–400 ms and successive-cycle features were compared with sham recordings of the same start or end state and with the independent stationary cell at the endpoint (Fig. F04–F05). The unit is the independent realization. The switch (0,0)→(20,20) is an onset of muscle rhythm from rest of both muscles. (4,4) is not rest. Phase-of-switch remains exploratory: effect sizes and intervals are in phase_exploratory.csv; no phase effect is claimed.
"""
    (run / "10_manuscript" / "results_section.md").write_text(results, encoding="utf-8")
    (run / "10_manuscript" / "report.md").write_text(
        results + "\n\n" + was_became + "\n\n" + dropped, encoding="utf-8"
    )
    (run / "final_report.md").write_text(
        f"# Theme G 18:24 revision `{run.name}`\n\n" + results + "\n" + dropped, encoding="utf-8"
    )


def verify_rebuild(run: Path) -> dict:
    mp = _csv(run, "05_processed/map_runs.csv")
    pts = _csv(run, "05_processed/map_points.csv")
    if mp.empty or pts.empty:
        return {"ok": False, "reason": "missing tables"}
    alt = agg_point(reclassify_frame(mp))
    m = pts.merge(alt, on=["i_flex", "i_ext"], suffixes=("_saved", "_re"))
    same = int((m["mode_type_saved"] == m["mode_type_re"]).sum()) if "mode_type_saved" in m else 0
    synth = _j(run / "03_tests" / "synth_measure.json")
    rest = _j(run / "06_statistics" / "rest_class_qa.json")
    out = {
        "ok": bool(synth.get("all_pass") and rest.get("pass_no_unilateral_in_rest") and same == len(m)),
        "synth_all_pass": synth.get("all_pass"),
        "rest_ok": rest.get("pass_no_unilateral_in_rest"),
        "map_mode_match": same,
        "map_n_points": int(len(m)),
    }
    write_json(run / "12_qa" / "rebuild_verify.json", out)
    return out


def copy_code(run: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    dst_root = run / "02_code" / "experiment"
    dst_root.mkdir(parents=True, exist_ok=True)
    for pkg in CODE_PKGS:
        src = PROJECT_ROOT / "experiment" / pkg
        dst = dst_root / pkg
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst, ignore=ignore)
    for name in CODE_FILES:
        src = PROJECT_ROOT / "experiment" / name
        if src.exists():
            shutil.copy2(src, dst_root / name)
    # relative reproduce helper
    (run / "11_reproducibility" / "reproduce.md").write_text(
        "From the project root, with this package's 02_code on PYTHONPATH or using the live experiment/ tree:\n\n"
        "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g_final.run_fix --n-jobs 12\n\n"
        "Rebuild tables from per-run CSV without resimulating the map:\n\n"
        "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g_final.s08_reprocess\n",
        encoding="utf-8",
    )


def file_manifest(run: Path) -> list[dict]:
    rows = []
    skip = {"__pycache__"}
    for f in run.rglob("*"):
        if not f.is_file() or any(p in skip for p in f.parts):
            continue
        if f.suffix == ".pyc":
            continue
        rel = f.relative_to(run).as_posix()
        h = sha256_file(f) if f.stat().st_size < 80_000_000 and f.suffix != ".npz" else None
        if f.suffix == ".npz":
            h = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16] + "_path"
        rows.append({"path": rel, "bytes": f.stat().st_size, "sha256": h or sha256_file(f)})
    return rows


def main(run_dir=None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    src = PKG / SRC_NAME
    write_manuscript(run)
    copy_code(run)
    n_link = _link_tree(src / "traces", run / "traces")
    append_log(run, f"s13: linked/copied traces n={n_link}")
    # rewrite any remaining absolute traces
    for csvp in list((run / "05_processed").glob("*.csv")) + list((run / "raw").glob("*.csv")):
        df = pd.read_csv(csvp, low_memory=False)
        if "trace" not in df.columns:
            continue
        df["trace"] = [
            ("traces/" + str(v).replace("\\", "/").split("traces/", 1)[1]) if isinstance(v, str) and "traces/" in str(v).replace("\\", "/") else v
            for v in df["trace"].tolist()
        ]
        df.to_csv(csvp, index=False)
    vrf = verify_rebuild(run)
    write_json(run / "11_reproducibility" / "seeds.json", {
        "dt0": SEED_DT0, "n_dt": N_DT, "survey0": SEED_SURVEY0, "n_survey": N_SURVEY,
        "n_dense": N_DENSE, "fact0_n": N_FACT, "switch0": SEED_SWITCH0, "n_switch": N_SWITCH,
    })
    write_json(run / "11_reproducibility" / "git_state.json", git_state())
    # split zips
    parts = {
        "tables_code_figures": lambda rel: not rel.as_posix().startswith("traces/"),
        "traces_switch": lambda rel: rel.as_posix().startswith("traces/switch/"),
        "traces_map_fact": lambda rel: rel.as_posix().startswith("traces/") and not rel.as_posix().startswith("traces/switch/"),
    }
    zinfo = []
    for tag, pred in parts.items():
        zp = PKG / f"{run.name}_{tag}.zip"
        if zp.exists():
            zp.unlink()
        n = 0
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
            for f in run.rglob("*"):
                if not f.is_file() or "__pycache__" in f.parts or f.suffix == ".pyc":
                    continue
                rel = f.relative_to(run)
                if pred(rel):
                    zf.write(f, f"{run.name}/{rel.as_posix()}")
                    n += 1
        zinfo.append({"part": tag, "path": zp.name, "bytes": zp.stat().st_size,
                      "sha256": sha256_file(zp), "n_files": n})
        append_log(run, f"s13: zip {tag} files={n} sha={zinfo[-1]['sha256'][:12]}")
    write_json(run / "11_reproducibility" / "package_parts.json", {
        "source_zip_untouched": "20261013_171512_b6e22e42d245.zip",
        "parts": zinfo,
        "verify": vrf,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    write_json(run / "manifest.json", {
        "run_id": run.name, "created_at": datetime.now(timezone.utc).isoformat(),
        "source_zip": "20261013_171512_b6e22e42d245.zip", "parts": zinfo, "verify": vrf,
    })
    write_json(run / "12_qa" / "readiness.json", {"status": "ready_g_1824", "verify": vrf, "parts": zinfo})
    orig = PKG / "20261013_171512_b6e22e42d245.zip"
    write_json(run / "00_input_audit" / "source_zip.json", {
        "path": orig.name if orig.exists() else None,
        "sha256": sha256_file(orig) if orig.exists() else None,
        "untouched": True,
    })
    append_log(run, f"s13: verify={vrf}")
    return {"verify": vrf, "parts": zinfo}


if __name__ == "__main__":
    main()
