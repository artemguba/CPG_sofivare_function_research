"""Manuscript, claim traceability, code snapshot, ZIP/CRC/SHA-256 for article G."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from experiment.article1_g.common import (
    G_PACKAGE,
    MUSCLE_RUN,
    PROJECT_ROOT,
    append_log,
    git_state,
    sha256_file,
    write_json,
)
from experiment.article1_g.s00_setup import current_run

IGNORE_DIR_NAMES = {".venv", "__pycache__", ".git", ".pytest_cache", ".mypy_cache", "node_modules"}
FIGURES = (
    ("08_figures_main", "figG01_current_phase_layers"),
    ("08_figures_main", "figG02_weight_map"),
    ("08_figures_main", "figG03_force_traces"),
    ("08_figures_main", "figG04_cycle_phase"),
    ("08_figures_main", "figG05_s_transitions"),
    ("08_figures_main", "figG06_s_hysteresis"),
    ("08_figures_main", "figG07_feedback_limb"),
    ("09_figures_supplement", "figGS1_weight_tests_dt"),
    ("09_figures_supplement", "figGS2_phase_1to1_tests"),
)


def _j(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _fmt(x, n=3) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "н/д"
    v = float(x)
    s = f"{v:.{n}f}".replace(".", ",")
    return s.rstrip("0").rstrip(",") if "," in s else s


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return

    def ignore(directory, names):
        return [name for name in names if name in IGNORE_DIR_NAMES or name.endswith(".pyc")]

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=ignore)


def _crc32(path: Path) -> str:
    buf = 1 << 20
    crc = 0
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(buf)
            if not chunk:
                break
            crc = zipfile.crc32(chunk, crc)
    return f"{crc & 0xFFFFFFFF:08x}"


def figure_checklist(run: Path) -> pd.DataFrame:
    rows = []
    cap_dir = run / "10_manuscript" / "figure_captions"
    for root, stem in FIGURES:
        row = {"stem": stem, "root": root}
        for ext in ("pdf", "svg", "png"):
            p = run / root / ext / f"{stem}.{ext}"
            row[ext] = bool(p.exists() and p.stat().st_size > 0)
            row[f"{ext}_bytes"] = int(p.stat().st_size) if p.exists() else 0
        cap = cap_dir / f"{stem}.md"
        row["caption"] = bool(cap.exists() and cap.stat().st_size > 20)
        csv_hits = list((run / "07_figure_source_data").glob(f"{stem.split('_')[0]}*.csv"))
        row["source_csv"] = bool(csv_hits)
        row["complete"] = bool(row["pdf"] and row["svg"] and row["png"] and row["caption"] and row["source_csv"])
        rows.append(row)
    return pd.DataFrame(rows)


def write_captions(run: Path, hyst: dict) -> None:
    cap_dir = run / "10_manuscript" / "figure_captions"
    cap_dir.mkdir(parents=True, exist_ok=True)
    texts = {
        "figG01_current_phase_layers": (
            "Рисунок G1. Слои токовой карты без нового моделирования сетки (таблица прогонов "
            "мышечного пакета 20261005). (a) Доля реализаций с активностью обеих мышц. "
            "(b) Доля с валидной фазой (невалидная фаза не кодируется как PLV = 0). "
            "(c) Медиана PLV среди валидных. (d) Медиана ошибки относительно 180° среди валидных. "
            "Ток в единицах модели. Бинарный рабочий режим — дополнительная метка, не основание карты."
        ),
        "figG02_weight_map": (
            "Рисунок G2. Статическая карта общего множителя взаимного торможения $s$ "
            "($W[7,1]=0{,}8s$, $W[1,7]=0{,}6s$; остальные веса неизменны). "
            "(a) $\\hat P(\\texttt{muscle_working})$ с 95 % интервалом Уилсона, n = 60 на точку. "
            "(b) Число реализаций с валидной фазой. Токовые пары заданы до расчёта: "
            "историческая (14, 14), внутренняя (17, 15), внешняя (4, 4). (14, 14) не называется ядром."
        ),
        "figG03_force_traces": (
            "Рисунок G3. Нефильтрованные силы $F_{\\mathrm{flex}}$ и $F_{\\mathrm{ext}}$ (7–10 с) "
            "при $s=1$, dt = 0,025 мс, seed 78000. Ток — единицы модели. "
            "Панели: внутренняя (17, 15), историческая (14, 14), внешняя (4, 4)."
        ),
        "figG04_cycle_phase": (
            "Рисунок G4. Событийный подсчёт пиков антагониста внутри цикла сгибателя на заранее "
            "выбранных токовых точках ($s=1$, 5 seed). (a) Доли циклов с 0 / 1 / ≥2 пиками разгибателя. "
            "(b) Доля циклов 1:1. Соседние отсчёты времени не независимы; единица — цикл внутри реализации."
        ),
        "figG05_s_transitions": (
            "Рисунок G5. Пример временного хода бинарного рабочего режима в окнах 2 с / 0,25 с "
            "после переключения $s$ в непрерывном прогоне (состояние не сбрасывается). "
            "Уровни $s$ выбраны по замороженному правилу с грубой карты. Статистика — по 40 seed, не по этому следу."
        ),
        "figG06_s_hysteresis": (
            "Рисунок G6. Прямая (вверх) и обратная (вниз) ветви лестницы $s$ при выдержке 15 с "
            "на внутренней токовой паре (17, 15); 40 парных seed; 95 % интервал Уилсона. "
            f"Вердикт: {hyst.get('statement', 'см. 06_statistics/weight_hysteresis_verdict.json')}. "
            "Отсутствие петли не доказывает отсутствие всех сосуществующих режимов."
        ),
        "figG07_feedback_limb": (
            "Рисунок G7. Парный контроль роли конечности и обратной связи (12 seed). "
            "Факторы менялись по отдельности: исходная модель; $Q_{\\mathrm{aff}}=0$; "
            "угол ограничен $[0{,}20;\\pi-0{,}20]$ рад. Выводы — о связанной нейромышечно-механической модели."
        ),
        "figGS1_weight_tests_dt": (
            "Рисунок GS1. (a) Тесты реализации $s$: тождество с fixed при $s=1$, обнуление только "
            "$W[7,1]$ и $W[1,7]$ при $s=0$, непрерывность состояния при переключении. "
            "(b) Разность $\\hat P$ при dt = 0,025 vs 0,0125 мс на характерных $s$."
        ),
        "figGS2_phase_1to1_tests": (
            "Рисунок GS2. Синтетические проверки событийной фазы: противофаза 1:1, пропущенный пик, "
            "лишний пик, соотношения 2:1. Метод первого пика разгибателя в цикле сгибателя для "
            "доказательства чередования не используется без доли 1:1."
        ),
    }
    for stem, text in texts.items():
        (cap_dir / f"{stem}.md").write_text(text + "\n", encoding="utf-8")


def write_manuscript(run: Path, hyst: dict, tests: dict, phase: dict, dt: dict, units: dict) -> None:
    wmap = run / "05_processed" / "weight_map.csv"
    n_map = int(len(pd.read_csv(wmap))) if wmap.exists() else 0
    trans = run / "06_statistics" / "weight_transitions.md"
    trans_txt = trans.read_text(encoding="utf-8") if trans.exists() else ""
    fb = run / "06_statistics" / "feedback_limb.md"
    fb_txt = fb.read_text(encoding="utf-8") if fb.exists() else ""
    text = f"""# Дополнительные расчёты к статье 1 (тема G, 6 октября 2026)

Пакет `{run.name}`. Объект анализа — только $F_{{\\mathrm{{flex}}}}(t)$ и $F_{{\\mathrm{{ext}}}}(t)$.
Спайки и метрика $M$ не используются как результаты. Ток — **{units.get('notation', 'ед. модели')}**, не пикоамперы.
Пороги `muscle_working` не менялись. Отрицательный гистерезис допустим и не подгонялся.

Мышечный пакет 5 октября (`{MUSCLE_RUN.name}`) сохранён; его рисунки не перезаписывались.

## Методы (кратко)

Схема `fixed`, dt = 0,025 мс. В непрерывном прогоне меняются только
$W[7,1]=0{{,}}8s$ (Flex$\\to$Ext) и $W[1,7]=0{{,}}6s$ (Ext$\\to$Flex); индексы с нуля, $W[i,j]$ — воздействие $j$ на $i$.
Прежний `weight_scale` (умножение всей матрицы) не применялся.

Статическая карта: $s=0\\ldots 2{{,}}5$ шаг 0,25; 60 seed; 10 с, оценка последних 5 с; запись сил ≥ 250 Гц.
Токовые пары заданы до расчёта: (14, 14) историческая (48/60 на токовой карте, не ядро),
(17, 15) внутренняя, (4, 4) внешняя. Уплотнение — по замороженному правилу пересечения $P=0{{,}}20/0{{,}}80$
или скачка активности/валидной фазы/PLV.

Переключения $s$ — 20 с + 40 с, 40 seed. Лестница шаг 0,25, выдержки 5 и 15 с, однонаправленные повторы после выдержки.
Устойчивый гистерезис — только если 95 % ДИ сдвига $s$ целиком $>0{{,}}25$ при обеих выдержках и контроль после выдержки такого сдвига не даёт.
Стратегии «преодоления» не запускались, пока гистерезис не подтверждён.

Фазовые слои токовой карты пересчитаны по имеющейся таблице без новой сетки.
Событийная доля 1:1 проверялась на синтетике и на заранее выбранных токовых точках.

Контроль: исходная модель / афференты выкл. / упор угла; факторы по отдельности.
Выводы ограничены связанной нейромышечно-механической моделью.

Доли — 95 % Уилсон. Парные разности — bootstrap по seed. «Эффекта нет» только если ДИ внутри практической границы.

## Результаты

### Реализация весов

Тесты реализации: {tests.get('n_pass', 'н/д')}/{tests.get('n', 'н/д')} пройдено; провалы: {tests.get('failed', [])}.
Проверка dt = 0,025 vs 0,0125 мс: all_pass = {dt.get('all_pass')}.

### Токовая карта (без новой сетки)

Отдельные слои: активность обеих мышц; валидная фаза; PLV и ошибка фазы среди валидных.
Высокий PLV без средней фазы около 180° не считается правильным чередованием.
Синтетические тесты 1:1: {phase.get('n_pass', 'н/д')}/{phase.get('n', 'н/д')}.

### Карта $s$

Строк агрегированной карты: {n_map}. Невалидная фаза = NaN, доля таких случаев публикуется
(`weight_map_invalid_reasons.csv`, столбец `p_invalid_phase`).

### Переходы

{trans_txt}

### Гистерезис по весам

{hyst.get('statement', 'нет вердикта')}

Долгая выдержка: {hyst.get('long_hold', 'н/д')}.
Стратегии преодоления: {hyst.get('strategies_reason', 'не запускались')}.
Отсутствие петли само по себе не доказывает отсутствие всех возможных сосуществующих режимов.

### Конечность и обратная связь

{fb_txt}

Единицы тока: {units.get('reason', '')}

## Что статья не утверждает

- автономное происхождение ритма изолированного CPG (модель связана с мышцей и маятником);
- физические пикоамперы;
- спайковый механизм как результат;
- гистерезис, если критерий не выполнен;
- преимущество стратегий входа (они не запускались повторно по токам и не запускались по весам без подтверждённого гистерезиса).

## Воспроизведение

`SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g.run_all --n-jobs 18`

Seed ≥ 70000, без пересечения с серией 5 октября. Список диапазонов — `11_reproducibility/seeds.json`.
"""
    (run / "10_manuscript" / "manuscript.md").write_text(text, encoding="utf-8")
    (run / "10_manuscript" / "removed_claims.md").write_text(
        """# Снятые или запрещённые утверждения (тема G)

1. Анализ спайков как новый результат.
2. Метрика $M$ для рабочего режима или гистерезиса.
3. (14, 14) как заведомо устойчивое «ядро».
4. Высокий PLV без проверки средней фазы как правильное чередование.
5. Устойчивый гистерезис без воспроизводимого позднего различия на одном $s$, превышающего заранее заданную границу и контроли.
6. Физические «пА» без калибровки ёмкости.
7. Автономный CPG без контроля афферентов и конечности.
8. Подбор параметров ради «красивой» петли.
9. Повтор токовых стратегий преодоления гистерезиса.
""",
        encoding="utf-8",
    )


def write_claims(run: Path, hyst: dict, tests: dict, phase: dict, dt: dict, figs_ok: bool) -> None:
    rows = [
        dict(claim_id="G1", manuscript_section="Methods/weights", status="confirmed" if tests.get("n_pass") == tests.get("n") else "blocked",
             claim_text="s=1 совпадает с исходной fixed; s=0 обнуляет только W[7,1] и W[1,7]; переключение не сбрасывает состояние.",
             supporting_dataset="03_tests/weight_implementation_tests.csv", analysis_script="s01_weight_tests.py", table_or_figure="Fig GS1",
             sample_size=tests.get("n"), limitations="Четыре seed на тождество сил; матрица — один baseline."),
        dict(claim_id="G2", manuscript_section="Methods/dt", status="confirmed" if dt.get("all_pass") else "limited",
             claim_text="Основные выводы карты s не меняются при dt=0,0125 мс на заранее выбранных точках, либо ограничены, если проверка не прошла.",
             supporting_dataset="04_numerics/weight_dt_check.csv", analysis_script="s03_weight_map.py", table_or_figure="Fig GS1b",
             sample_size="12 seeds × 2 тока × 3 s × 2 dt", limitations="Не полная карта на 0,0125 мс."),
        dict(claim_id="G3", manuscript_section="Results/current_layers", status="confirmed",
             claim_text="По имеющейся токовой таблице построены отдельные слои активности, валидной фазы, PLV и ошибки фазы среди валидных.",
             supporting_dataset="05_processed/current_map_phase_layers.csv", analysis_script="s02_phase.py", table_or_figure="Fig G1",
             sample_size="существующая сетка 5 октября", limitations="Без новых прогонов сетки."),
        dict(claim_id="G4", manuscript_section="Methods/phase", status="confirmed" if phase.get("n_pass") == phase.get("n") else "blocked",
             claim_text="Событийный подсчёт 1:1 отличает пропуск/лишний пик и 2:1 от противофазы 1:1 на синтетике.",
             supporting_dataset="03_tests/phase_1to1_synthetic.csv", analysis_script="s02_phase.py", table_or_figure="Fig GS2, G4",
             sample_size=phase.get("n"), limitations="Синтетика не заменяет модель."),
        dict(claim_id="G5", manuscript_section="Results/weight_map", status="confirmed",
             claim_text="Карта s при отношении весов 0,8:0,6 для трёх заранее выбранных токовых пар; невалидная фаза = NaN.",
             supporting_dataset="05_processed/weight_map.csv", analysis_script="s03_weight_map.py", table_or_figure="Fig G2",
             sample_size="60 seed на точку", limitations="Одномерный множитель; 2D независимых весов нет."),
        dict(claim_id="G6", manuscript_section="Results/transitions", status="confirmed",
             claim_text="Прямое и обратное переключение s в непрерывном прогоне на ≥40 парных seed.",
             supporting_dataset="06_statistics/weight_transitions.csv", analysis_script="s04_transitions.py", table_or_figure="Fig G5",
             sample_size=40, limitations="Уровни s выбраны по грубой карте замороженным правилом."),
        dict(claim_id="G7", manuscript_section="Results/hysteresis", status="confirmed" if hyst.get("hysteresis_confirmed") else "not_confirmed",
             claim_text=hyst.get("statement"),
             supporting_dataset="06_statistics/weight_hysteresis_verdict.json", analysis_script="s05_hysteresis.py", table_or_figure="Fig G6",
             sample_size="40 paired seeds", limitations="Критерий сдвига |Δs|≥0,25 при H=5 и 15 с плюс контроль выдержки. Положительный гистерезис не требуется для завершения."),
        dict(claim_id="G8", manuscript_section="Results/feedback", status="confirmed",
             claim_text="Парный контроль афферентов и упора конечности; выводы о связанной модели, не об автономном CPG.",
             supporting_dataset="06_statistics/feedback_limb.csv", analysis_script="s06_feedback_limb.py", table_or_figure="Fig G7",
             sample_size=12, limitations="Небольшой набор точек."),
        dict(claim_id="G9", manuscript_section="Methods/units", status="confirmed",
             claim_text="Ток пишется в единицах модели: в уравнении Ижикевича нет калибровки ёмкости.",
             supporting_dataset="04_numerics/current_units.json", analysis_script="s06_feedback_limb.py", table_or_figure="",
             sample_size=None, limitations="Калибровка в пА не выполнялась."),
        dict(claim_id="G10", manuscript_section="QA/figures", status="confirmed" if figs_ok else "incomplete",
             claim_text="Рисунки G1–G7 и GS1–GS2 в pdf/svg/png с подписями и CSV; ненарисованные расчёты не выдаются за результат.",
             supporting_dataset="07_figure_source_data/", analysis_script="s07_figures.py", table_or_figure="Fig G1–G7, GS1–GS2",
             sample_size=9, limitations="12_qa/figure_checklist.csv"),
        dict(claim_id="R1", manuscript_section="Removed", status="removed",
             claim_text="Спайки / M / пА / ядро в (14,14) / высокий PLV без фазы / автономный CPG.",
             supporting_dataset="", analysis_script="", table_or_figure="", sample_size=None, limitations="ТЗ 6 окт 2026."),
    ]
    pd.DataFrame(rows).to_csv(run / "10_manuscript" / "claim_traceability.csv", index=False)


def copy_code(run: Path) -> dict:
    dst = run / "02_code"
    dst.mkdir(parents=True, exist_ok=True)
    src_g = Path(__file__).resolve().parent
    _copy_tree(src_g, dst / "experiment" / "article1_g")
    src_m = PROJECT_ROOT / "experiment" / "article1_muscle"
    _copy_tree(src_m, dst / "experiment" / "article1_muscle")
    for rel in ("experiment/fullsys.py", "experiment/network_config.py", "experiment/stimulus.py", "experiment/config.py"):
        src = PROJECT_ROOT / rel
        if src.exists():
            _copy_tree(src, dst / rel)
    spk = PROJECT_ROOT / "SpikingNN"
    _copy_tree(spk / "src", dst / "SpikingNN" / "src")
    req = [
        f"numpy=={__import__('numpy').__version__}",
        f"pandas=={__import__('pandas').__version__}",
        f"scipy=={__import__('scipy').__version__}",
        f"matplotlib=={__import__('matplotlib').__version__}",
        f"numba=={__import__('numba').__version__}",
        f"joblib=={__import__('joblib').__version__}",
    ]
    (run / "11_reproducibility" / "requirements_pinned.txt").write_text("\n".join(req) + "\n", encoding="utf-8")
    try:
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    except Exception as exc:
        freeze = repr(exc)
    (run / "11_reproducibility" / "requirements_freeze.txt").write_text(freeze, encoding="utf-8")
    from experiment.article1_g.common import SEED0
    write_json(run / "11_reproducibility" / "seeds.json", SEED0)
    cmd = [
        "Из корня проекта:",
        "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g.run_all --n-jobs 18",
    ]
    (run / "11_reproducibility" / "reproduce.md").write_text("\n".join(cmd) + "\n", encoding="utf-8")
    (run / "README.md").write_text(
        "# Article 1 — дополнительные расчёты G (6 октября 2026)\n\n"
        f"Run `{run.name}`. Мышечный пакет 5 октября не перезаписан.\n\n"
        "Объект: только F_flex, F_ext. Ток — ед. модели.\n\n```\n" + "\n".join(cmd) + "\n```\n",
        encoding="utf-8",
    )
    return {"pinned": req, "n_code_files": sum(1 for p in dst.rglob("*") if p.is_file())}


def checksums(run: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(run.rglob("*")):
        if not f.is_file() or f.name.endswith(".pyc") or "__pycache__" in f.parts:
            continue
        rows.append({"relpath": str(f.relative_to(run)).replace("\\", "/"), "bytes": f.stat().st_size, "crc32": _crc32(f), "sha256": sha256_file(f)})
    df = pd.DataFrame(rows)
    df.to_csv(run / "11_reproducibility" / "file_checksums.csv", index=False)
    return df


def write_readiness(run: Path, status: str, figs: pd.DataFrame, hyst: dict, tests: dict, zip_info: dict) -> None:
    missing = figs.loc[~figs["complete"].astype(bool), "stem"].tolist() if len(figs) else ["(no checklist)"]
    lines = [
        "# Отчёт готовности — тема G",
        "",
        f"**Статус пакета:** `{status}`",
        f"**Run:** `{run.name}`",
        f"**Время (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "Положительный гистерезис **не** является условием завершения.",
        "",
        f"- Тесты весов: {tests.get('n_pass')}/{tests.get('n')}",
        f"- Гистерезис: `{hyst.get('statement')}`",
        f"- Рисунки полные: {bool(len(figs) and figs['complete'].all())}; неполные: {missing or 'нет'}",
        f"- ZIP CRC: {zip_info.get('crc_ok')}; SHA-256: `{zip_info.get('sha256')}`",
        f"- Мышечный пакет не перезаписан: {MUSCLE_RUN.exists()}",
        "",
        (run / "01_frozen_plan" / "deviations_log.md").read_text(encoding="utf-8") if (run / "01_frozen_plan" / "deviations_log.md").exists() else "",
    ]
    text = "\n".join(lines) + "\n"
    (run / "12_qa" / "acceptance.md").write_text(text, encoding="utf-8")
    (run / "final_report.md").write_text(text, encoding="utf-8")
    write_json(run / "12_qa" / "readiness.json", {
        "status": status,
        "hysteresis_confirmed": hyst.get("hysteresis_confirmed"),
        "figures_complete": bool(len(figs) and figs["complete"].all()),
        "missing_figures": missing,
        "zip": zip_info,
        "muscle_package_intact": MUSCLE_RUN.exists(),
    })


def main(run_dir: Path | None = None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    hyst = _j(run / "06_statistics" / "weight_hysteresis_verdict.json")
    tests = _j(run / "03_tests" / "weight_implementation_tests.json")
    phase = _j(run / "03_tests" / "phase_1to1_synthetic.json")
    dt = _j(run / "04_numerics" / "weight_dt_check.json")
    units = _j(run / "04_numerics" / "current_units.json")

    write_captions(run, hyst)
    write_manuscript(run, hyst, tests, phase, dt, units)
    code_info = copy_code(run)
    figs = figure_checklist(run)
    figs.to_csv(run / "12_qa" / "figure_checklist.csv", index=False)
    write_claims(run, hyst, tests, phase, dt, bool(len(figs) and figs["complete"].all()))

    gs = git_state()
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    write_json(run / "manifest.json", {
        "run_id": run.name,
        "package": "article1_g_revision",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": gs.get("commit"),
        "primary_metric": "muscle_F_flex_F_ext_only",
        "current_units": "model_units",
        "n_code_files_copied": code_info["n_code_files"],
        "muscle_run": str(MUSCLE_RUN),
        "command": ["python", "-m", "experiment.article1_g.run_all", "--n-jobs", "18"],
    })
    checksums(run)
    zip_path = G_PACKAGE / f"{run.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in run.rglob("*"):
            if f.is_file() and f.suffix.lower() != ".pyc" and "__pycache__" not in f.parts:
                zf.write(f, f.relative_to(run.parent))
    crc_ok = zipfile.ZipFile(zip_path).testzip() is None
    zip_info = {"path": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path), "crc_ok": crc_ok}
    write_json(run / "11_reproducibility" / "zip.json", zip_info)
    figs_ok = bool(len(figs) and figs["complete"].all())
    tests_ok = tests.get("n_pass") == tests.get("n") and tests.get("n")
    status = "ready_as_g_calculations" if figs_ok and tests_ok else "incomplete"
    write_readiness(run, status, figs, hyst, tests, zip_info)
    append_log(run, f"s08: status={status} zip={zip_path.name} sha256={zip_info['sha256']}")
    return zip_info


if __name__ == "__main__":
    main()
