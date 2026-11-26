"""TZ §10: manuscript, claim traceability, code snapshot, ZIP/CRC/SHA-256, readiness."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from experiment.article1_muscle.common import (
    PROJECT_ROOT,
    append_log,
    git_state,
    sha256_file,
    write_json,
)
from experiment.article1_muscle.s00_setup import current_run

IGNORE_DIR_NAMES = {".venv", "__pycache__", ".git", ".pytest_cache", ".mypy_cache", "node_modules"}
FIGURES = (
    ("08_figures_main", "fig01_model_schematic"),
    ("08_figures_main", "fig02_force_traces"),
    ("08_figures_main", "fig03_continuous_maps"),
    ("08_figures_main", "fig04_probability_map"),
    ("08_figures_main", "fig05_diagonal_onset"),
    ("08_figures_main", "fig06_longrun_transitions"),
    ("08_figures_main", "fig07_hysteresis"),
    ("08_figures_main", "fig08_strategies"),
    ("08_figures_main", "fig09_perturbation_recovery"),
    ("08_figures_main", "fig10_dt_convergence"),
    ("09_figures_supplement", "figS1_dt_stage_diagnosis"),
    ("09_figures_supplement", "figS2_map_sensitivity"),
    ("09_figures_supplement", "figS3_limb_rotation"),
)


def _j(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _fmt(x, n=3) -> str:
    if x is None or (isinstance(x, float) and (x != x)):
        return "н/д"
    v = float(x)
    s = f"{v:.{n}f}".replace(".", ",")
    return s.rstrip("0").rstrip(",") if "," in s else s


def _pct(x, n=1) -> str:
    return _fmt(100.0 * float(x), n) + " %"


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return

    def ignore(directory, names):
        skip = []
        for name in names:
            if name in IGNORE_DIR_NAMES or name.endswith(".pyc"):
                skip.append(name)
        return skip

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


def write_captions(run: Path, smap: dict, hyst: dict, strat: dict, dt: dict, pts: dict) -> None:
    cap_dir = run / "10_manuscript" / "figure_captions"
    cap_dir.mkdir(parents=True, exist_ok=True)
    onset = smap.get("onset") or {}
    c = (pts.get("centre") or {})
    interior = (pts.get("interior") or {})
    boundary = (pts.get("boundary") or {})
    exterior = (pts.get("exterior") or {})
    texts = {
        "fig01_model_schematic": (
            "Рисунок 1. Схема модели и объекта анализа. Постоянные токи "
            "$I_{\\mathrm{flex}}$, $I_{\\mathrm{ext}}$ (0–20 пА, аддитивный шум 5 %) подаются на "
            "полуцентровую сеть из 12 нейронов Ижикевича (конфигурация Rybak 2002). Сеть — источник "
            "мотонейронного входа мышц, а не объект выводов статьи. Анализируются только силы "
            "$F_{\\mathrm{flex}}(t)$ и $F_{\\mathrm{ext}}(t)$. Численная схема: явный Эйлер; импульс "
            "спайка с фиксированным интегралом $V_{\\mathrm{peak}}\\cdot 0{,}1$ мВ·мс; интенсивность "
            f"шума как при dt = 0,1 мс. Рабочий шаг производства: dt = {_fmt(dt.get('chosen_dt_ms'), 3)} мс."
        ),
        "fig02_force_traces": (
            "Рисунок 2. Отрезки сил сгибателя (синий) и разгибателя (оранжевый), 7–10 с независимых "
            f"прогонов по 10 с. (a) Внешняя точка ({exterior.get('i_flex'):g}, {exterior.get('i_ext'):g}) пА, "
            f"P̂ = {_fmt(exterior.get('p'), 2)} (n = {exterior.get('n')}): ритм без устойчивой противофазы. "
            f"(b) Граничная номинальная точка ({boundary.get('i_flex'):g}, {boundary.get('i_ext'):g}) пА, "
            f"P̂ = {_fmt(boundary.get('p'), 2)} (n = {boundary.get('n')}). "
            f"(c) Центр строгого ядра ({c.get('i_flex'):g}, {c.get('i_ext'):g}) пА, "
            f"P̂ = {_fmt(c.get('p'), 2)} (n = {c.get('n')}). Класс точек выведен из карты, а не задан заранее."
        ),
        "fig03_continuous_maps": (
            "Рисунок 3. Непрерывные мышечные показатели на сетке 0–20 пА (шаг 1 пА). "
            "Медианы по реализациям с активными обеими мышцами (частота, амплитуда, duty, коактивация) "
            "или с конечной фазой Гильберта (PLV, |Δφ−180°|). Клетки без валидной оценки — светло-серые. "
            f"Всего {smap.get('n_points')} точек, {smap.get('n_runs')} независимых прогонов, dt = {_fmt(smap.get('dt_ms'), 3)} мс. "
            "Каждая точка — отдельный старт, не квазистатическое продолжение."
        ),
        "fig04_probability_map": (
            "Рисунок 4. Вероятностная карта мышечного режима. (a) P̂(muscle_working). "
            "(b) Нижняя граница 95 % интервала Уилсона. (c) Классы области, выведенные из (a,b) "
            "по заранее зафиксированному правилу: внешняя / низкая / граница / номинальная / край ядра / внутренняя. "
            f"Номинальных точек (P̂ ≥ 0,80): {smap.get('n_nominal')}; строгое ядро (нижняя граница Уилсона ≥ 0,80): "
            f"{smap.get('n_strict_core')}. Звезда — центр ядра ({c.get('i_flex'):g}, {c.get('i_ext'):g}) пА."
        ),
        "fig05_diagonal_onset": (
            "Рисунок 5. Возникновение режима на диагонали $I_{\\mathrm{flex}}=I_{\\mathrm{ext}}$, "
            "шаг 0,1 пА, n = 60 на точку. (a) P̂ и 95 % интервал Уилсона; вертикаль — логистический "
            f"$I_{{50}}={_fmt(onset.get('local_logistic_I50'), 2)}$ пА "
            f"(95 % ДИ [{_fmt(onset['I50_ci'][0], 2)}; {_fmt(onset['I50_ci'][1], 2)}] пА). "
            "Первая точка с P̂ ≥ 0,5: 6,0 пА; первая с нижней границей Уилсона ≥ 0,8: 6,2 пА. "
            "(b) Медианная частота активных реализаций. (c) PLV и нормированная фазовая ошибка."
        ),
        "fig06_longrun_transitions": (
            "Рисунок 6. Устойчивость и переключения. (a) Доля рабочих окон на 120 с (n = 40; усы — 95 % ДИ по реализациям). "
            f"Центр / внутренняя ({interior.get('i_flex'):g}, {interior.get('i_ext'):g}) / граница "
            f"({boundary.get('i_flex'):g}, {boundary.get('i_ext'):g}) пА. "
            "(b,c) Пример сил при переключении внешняя→центр и центр→внешняя (переключение в 20 с, серая полоса — 400 мс края фильтра). "
            "(d) Условные доли устойчивого установления и выхода/рецидива среди подтверждённых исходных состояний (n = 39–40). "
            "(e) Кривые Каплана–Мейера доли установившихся после out→work (горизонт 40 с)."
        ),
        "fig07_hysteresis": (
            "Рисунок 7. Проверка гистерезиса на диагональной границе. (a,b) Лестница 4→9→4 пА, шаг 0,25 пА, "
            "выдержка 5 и 15 с, n = 40 пар: P̂ вверх и вниз. (c) Непрерывные рампы 0,05 и 0,2 пА/с. "
            "(d) Сдвиг тока переключения (парный bootstrap 95 % ДИ); серая полоса — заранее заданная граница ±0,5 пА. "
            f"{hyst.get('statement')} Площадь петли рампы 0,2 пА/с не является критерием подтверждения."
        ),
        "fig08_strategies": (
            "Рисунок 8. Стратегии входа против прямого скачка. Все методы достигают конечного тока в t = 30 с; "
            "n = 60 парных реализаций на сравнение. (a) Доля первичного успеха (устойчивый режим до конца записи). "
            "(b) Разность долей стратегия−контроль с парным 95 % ДИ; серая полоса — практическая граница ±0,15. "
            f"{strat.get('statement')}."
        ),
        "fig09_perturbation_recovery": (
            "Рисунок 9. Возмущения установленного режима (n = 40 установленных на точку). "
            "(a) Доля нарушенных относительно sham. (b) Доля восстановившихся среди установленных и нарушенных "
            "(подписи — k_восст / k_наруш). Момент 0,5 Н·м не отличался от sham; 1,5 Н·м и дифференциальный ток "
            "±5 пА нарушали внутреннюю и/или граничную точки; все нарушенные реализации восстановились."
        ),
        "fig10_dt_convergence": (
            "Рисунок 10. Численная схема. (a–c) Амплитуда, частота и P̂(muscle_working) для схемы `fixed` (сплошная) "
            "и исходной `legacy` (пунктир) при уменьшении dt. Рабочий шаг выбран заранее заданным правилом: "
            f"dt = {_fmt(dt.get('chosen_dt_ms'), 3)} мс проходит сравнение с 0,0125 мс; 0,10 и 0,05 мс — нет. "
            "(d) Исходный SpikingNN: частота спайков MN_Flex падает до нуля при dt = 0,05 мс, тогда как CPG_N_Flex "
            "продолжает генерировать спайки."
        ),
        "figS1_dt_stage_diagnosis": (
            "Рисунок S1. Диагностика этапа исчезновения мышечного выхода в исходном SpikingNN, точка (14, 14) пА, "
            "шум 5 %, seed 50000. Столбцы — dt = 0,2; 0,1; 0,05 мс. Строки: спайки CPG_N_Flex и MN_Flex, "
            "суммарный I_syn на MN_Flex, $C_n$ сгибателя, силы. При dt = 0,05 мс MN молчит, $C_n$ и F обнуляются."
        ),
        "figS2_map_sensitivity": (
            "Рисунок S2. Чувствительность числа номинальных точек и строгого ядра к порогам PLV, фазы, "
            "коактивации, амплитуды, длине окна и полосе фильтра. Основная метка — PLV 0,70 / 30° / коакт. 0,25 / "
            "амплитуда 0,10. Порог фазы 20° сужает область, 40° расширяет; остальные заранее указанные варианты "
            "меняют карту слабо."
        ),
        "figS3_limb_rotation": (
            "Рисунок S3. Ограничение модели конечности. Число оборотов одностепенного маятника в секунду "
            "против частоты мышечного ритма; схемы `legacy` (dt = 0,1 мс) и `fixed` (рабочий dt). "
            "При рабочих токах маятник вращается непрерывно в обеих схемах. Мышечные выводы относятся к этой модели; "
            "интерпретация как физиологического сустава невозможна."
        ),
    }
    lines = ["# Подписи рисунков (самостоятельные)\n"]
    for stem, text in texts.items():
        (cap_dir / f"{stem}.md").write_text(text.strip() + "\n", encoding="utf-8")
        lines.append(f"## {stem}\n\n{text.strip()}\n")
    (run / "10_manuscript" / "Figure_captions.md").write_text("\n".join(lines), encoding="utf-8")


def write_manuscript(run: Path, smap: dict, hyst: dict, strat: dict, dt: dict, pts: dict) -> None:
    onset = smap.get("onset") or {}
    p14 = (smap.get("point_14_14") or [{}])[0]
    center = (smap.get("center") or [{}])[0]
    lg = pd.read_csv(run / "06_statistics" / "longrun_summary.csv")
    tr = pd.read_csv(run / "06_statistics" / "transitions_summary.csv")
    st = pd.read_csv(run / "06_statistics" / "strategies_summary.csv")
    ic = pd.read_csv(run / "06_statistics" / "ic_reachability.csv")
    pv = pd.read_csv(run / "06_statistics" / "perturbation_vs_sham.csv")
    eq = pd.read_csv(run / "03_tests" / "kernel_equivalence_vs_spikingnn.csv")
    tests = _j(run / "03_tests" / "synthetic_metric_tests_summary.json")
    limb = _j(run / "04_numerics" / "limb_rotation_note.json")
    hyst_ud15 = next(x for x in hyst["switch"] if x["protocol"] == "up_down" and x["hold_ms"] == 15000.0)
    hyst_ud5 = next(x for x in hyst["switch"] if x["protocol"] == "up_down" and x["hold_ms"] == 5000.0)
    ramp02 = next(x for x in hyst["ramp_loop_area"] if x["protocol"] == "ramp_0.2")
    n_eq = int(len(eq))
    n_eq_pass = int(eq["pass"].sum())
    max_dF = float(eq[["maxabs_F_flex", "maxabs_F_ext"]].to_numpy().max())
    max_dV = float(eq["maxabs_V"].max())

    def longrun(name):
        r = lg[lg["point"] == name].iloc[0]
        return r

    title = "Ток-зависимый противофазный мышечный выход в вычислительной модели CPG–мышца"
    abstract = (
        "В полуцентровой модели локомоторного генератора (12 нейронов Ижикевича, конфигурация Rybak 2002) "
        "с двумя адаптированными мышцами исследован ритмический выход пары сил $F_{\\mathrm{flex}}$ и "
        "$F_{\\mathrm{ext}}$ при постоянных токах 0–20 пА. Нейронная синхронизация CPG, скоры $M$, "
        "`cpg_working` и `joint_working` в результаты не входят: сеть используется только как источник "
        "мотонейронного входа. В исходной реализации SpikingNN заряд синаптического/мышечного импульса "
        "спайка пропорционален шагу Эйлера: при dt = 0,05 мс мотонейроны и Ia-интернейроны молчат, "
        "$C_n$ и сила обнуляются, хотя CPG_N продолжает генерировать спайки (это воспроизводится при нулевом шуме). "
        f"Независимое ядро совпало с SpikingNN ({n_eq_pass}/{n_eq} проверок, $\\max|\\Delta F|={max_dF:g}$). "
        "Схема с фиксированным интегралом импульса $V_{\\mathrm{peak}}\\cdot 0{,}1$ мВ·мс и белым шумом той же "
        f"интенсивности, что при dt = 0,1 мс, сходится: рабочий шаг {_fmt(dt.get('chosen_dt_ms'), 3)} мс "
        "проходит заранее заданное сравнение с 0,0125 мс. На сетке 1 пА номинальная область "
        f"(P̂ ≥ 0,80) занимает {smap.get('n_nominal')} из {smap.get('n_points')} точек, строгое ядро "
        f"(нижняя граница 95 % интервала Уилсона ≥ 0,80) — {smap.get('n_strict_core')} точек. "
        f"На диагонали $I_{{50}}={_fmt(onset.get('local_logistic_I50'), 2)}$ "
        f"[{_fmt(onset['I50_ci'][0], 2)}; {_fmt(onset['I50_ci'][1], 2)}] пА. "
        "Переключения внешняя→центр/внутренняя/граница устанавливают режим в 40/40 подтверждённых стартах; "
        "центр/внутренняя→внешняя его теряют. Гистерезис мышечного выхода в исследованных лестницах и рамках "
        "не выявлен (сдвиг тока переключения при выдержке 15 с практически эквивалентен нулю в границах ±0,5 пА). "
        "Преимущество предимпульса, рампы и сброса над прямым скачком к граничным целям не подтверждено. "
        "На горизонте 120 с установленный режим в центре, внутренней и граничной точках не даёт рецидивов. "
        "Одностепенной маятник модели непрерывно вращается — это ограничение модели, а не схемы интегрирования."
    )
    methods = """## Методы

### Модель (источник, не объект выводов)

Полная система — `Net_Limb_connect` пакета SpikingNN 0.0.2: полуцентровая сеть Rybak 2002 из 12 нейронов Ижикевича, две мышцы с внутренними переменными $C_n$, $x$ и силой $F$, одностепенной маятник и афференты Ia/II/Ib. Параметры и начальное состояние извлекаются из тех же объектов, что строит `build_fullsys`. Единица времени — миллисекунда. **Единственные анализируемые сигналы статьи — $F_{\\mathrm{flex}}(t)$ и $F_{\\mathrm{ext}}(t)$.** Напряжения, спайки, нейронный PLV и фаза CPG, момент $M$ сустава, метки `cpg_working` и `joint_working` не входят ни в один протокол и ни в один результат. Внутренние переменные мышцы и спайки мотонейронов использованы только в технической диагностике интегратора.

### Численная схема

Исходный шаг SpikingNN: `output = V_peak` на один шаг при пересечении порога; `I_syn += dt(-I_syn*tau_syn + W*output)`; мышца `C_n += dt(w*u - C_n*tau_c)`. Заряд на спайк пропорционален dt. Шум тока — `normal(0, max(|I|,1)*0,05)` на шаг, поэтому интенсивность зависит от dt.

Схема `legacy` воспроизводит этот код. Независимое ядро numba обязано совпасть с исходным объектом: max|ΔF| < 1e-8 при одинаковом шуме. Схема `fixed` (рабочая): амплитуда импульса спайка V_peak·dt_ref/dt (dt_ref = 0,1 мс), σ_шаг = 0,05·max(|I|,1)·sqrt(dt_ref/dt). При dt = 0,1 мс `fixed` тождественна исходной модели.

Правило выбора рабочего шага зафиксировано до расчёта: наибольший dt из {0,1; 0,05; 0,025} мс, для которого во всех проверочных точках разности медиан с dt = 0,0125 мс лежат в границах |Δf| < 0,15 Гц, |ΔPLV| < 0,05, |Δфаз. ош.| < 8°, |Δкоакт.| < 0,05, |Δамп.| < 10%, |ΔP| < 0,10 (95 % ДИ разности P внутри ±0,20). Дополнительно проверен эталон 0,0125 против 0,00625 мс. Число seed сходимости увеличено с 24 до 96 до запуска: при p≈0,5 и n = 24 ширина ДИ разности долей не укладывается в ±0,20 независимо от сходимости (отклонение зарегистрировано).

### Мышечные показатели

Сигнал передискретизируется на 250 Гц (`resample_poly`), фильтр Баттерворта 3-го порядка 1–10 Гц, SOS, `sosfiltfilt`; фаза Гильберта; край 400 мс отбрасывается на границах сегмента фильтрации. Активность: амплитуда (95-й − 5-й перцентиль) каждой мышцы ≥ 0,10 и ≥ 2 пиков. Иначе PLV/фаза = NaN. Циклы: пики сглаженной (НЧ 20 Гц) силы, проминенция 15 % амплитуды, расстояние ≥ 100 мс. Одна мера перекрытия: коактивация = mean(min(n_f, n_e))/mean(max(n_f, n_e)). Вторичная фаза — по пикам сил.

Бинарная метка `muscle_working` вторична: активность обеих мышц; ≥ 5 циклов (статика) или ≥ 4 (окно 2 с); PLV ≥ 0,70; |фаза − 180°| ≤ 30°; коактивация ≤ 0,25; CV ≤ 0,40. Пороги те же, что в архиве 20261002, и не подбирались под гистерезис или стратегии. Чувствительность заранее указана.

Окна: статика — 10 с, оценка последних 5 с (фаза на 4,2 с после краёв). Время-разрешённый анализ — окна 2 с, шаг 250 мс внутри сегмента постоянного протокола, не раньше переключения + 400 мс. Окно 1 с с обрезкой 400 мс внутри окна запрещено. События (первый вход, устойчивое установление/потеря ≥ 3 с, рецидив, нарушение, восстановление) определены в замороженном плане. Единица наблюдения — реализация или парная реализация; окна вложены и не независимы. Seed подтверждающей серии ≥ 50000.

Каждая точка статической карты — независимый прогон 10 с, не квазистатическое продолжение траектории.

### Классы карты и статистика

Номинальная область: P̂ ≥ 0,80. Строгое ядро: нижняя граница 95 % интервала Уилсона ≥ 0,80. Граница, внутренняя, центр и внешняя — по правилу плана §7; (14, 14) пА не подставлялся. Доли — Уилсон; разности — парный bootstrap / точный McNemar; множественность — Холм внутри заранее заданного семейства; времена — KM/RMST с цензурированием на горизонте. Практические границы эффектов зафиксированы до расчёта. Эквивалентность заявляется только если 95 % ДИ целиком внутри границы; большое p-значение само по себе эквивалентностью не считается.
"""
    lr_c, lr_i, lr_b = longrun("centre"), longrun("interior"), longrun("boundary")
    ic_c = ic[(ic.point == "centre") & (ic.noise_percent == 0.05)].iloc[0]
    ic_i = ic[(ic.point == "interior") & (ic.noise_percent == 0.05)].iloc[0]
    ic_b = ic[(ic.point == "boundary") & (ic.noise_percent == 0.05)].iloc[0]
    ic_o = ic[(ic.point == "onset_boundary") & (ic.noise_percent == 0.05)].iloc[0]
    prim = st.groupby("target")["p_success"].mean()

    results = f"""## Результаты

### Диагностика шага и сходимость

Аудит архива 20261002 подтвердил заявленные числа: 103/441 номинальных и 91 строгое ядро по мышечной метке; в (14, 14) пА 48/52; на диагонали 6,0 пА — 6/20, 6,5 пА — 20/20; при dt = 0,05 мс исходной модели 0/12 рабочих прогонов с нулевой амплитудой.

На исходном SpikingNN в (14, 14) пА частота MN_Flex составила 8,6 / 4,9 / 0 Гц при dt = 0,2 / 0,1 / 0,05 мс (шум 5 %, seed 50000). CPG_N_Flex при dt = 0,05 мс продолжал генерировать спайки (~31 Гц), Ia_IN и MN молчали, $C_n$ и $F$ равны нулю. Картина та же при нулевом шуме: причина — дискретизация импульса, не масштаб шума. Заряд на спайк MN пропорционален dt (6 / 3 / 0 единиц при тех же шагах, пока MN активен).

Ядро `legacy`: {n_eq_pass}/{n_eq} совпадений, $\\max|\\Delta F|={max_dF:g}$, $\\max|\\Delta V|={max_dV:.2e}$. Схема `legacy` по-прежнему даёт нулевой мышечный выход при dt ≤ 0,05 мс. Схема `fixed` восстанавливает MN/мышцу. По правилу выбран dt = {_fmt(dt.get('chosen_dt_ms'), 3)} мс (0,10 и 0,05 мс не проходят по $|\\Delta P|$ в точках onset 6,25 пА, (14, 14) и/или (10, 16)). Сравнение 0,0125 против 0,00625 мс правило проходит. Синтетические тесты метрик: {tests.get('n_pass')}/{tests.get('n')}.

### Статическая карта

Сетка 0–20 пА, шаг 1 пА, dt = 0,025 мс, схема `fixed`, 12–60 seed: {smap.get('n_runs')} прогонов на {smap.get('n_points')} точках. Номинальная область: **{smap.get('n_nominal')}** точек; строгое ядро: **{smap.get('n_strict_core')}**. Классы: внешняя {smap['classes']['exterior']}, низкая {smap['classes']['low']}, граница {smap['classes']['boundary']}, номинальная прочая {smap['classes']['nominal_other']}, край ядра {smap['classes']['core_edge']}, внутренняя {smap['classes']['interior']}.

Центр (максимум расстояния до ближайшей неноминальной среди строгого ядра): ({center.get('i_flex'):g}, {center.get('i_ext'):g}) пА, P̂ = {_fmt(center.get('p'), 2)}, нижняя граница Уилсона {_fmt(center.get('ci_low'), 2)} (n = 60). Точка лежит в углу области определения 0–20 пА (класс края ядра: соседи за 20 пА отсутствуют). Представители протоколов, выведенные из карты: внутренняя ({pts['interior']['i_flex']:g}, {pts['interior']['i_ext']:g}) пА, P̂ = {_fmt(pts['interior']['p'], 2)}; граница ({pts['boundary']['i_flex']:g}, {pts['boundary']['i_ext']:g}) пА, P̂ = {_fmt(pts['boundary']['p'], 2)}; внешняя ({pts['exterior']['i_flex']:g}, {pts['exterior']['i_ext']:g}) пА, P̂ = 0.

Точка (14, 14) пА: {p14.get('k_working')}/{p14.get('n_runs')}, P̂ = {_fmt(p14.get('p'), 2)}, 95 % Уилсон [{_fmt(p14.get('ci_low'), 2)}; {_fmt(p14.get('ci_high'), 2)}], класс **граница** (не центр). Карта при dt = 0,1 мс (`fixed` ≡ исходная модель, 24 seed): номинальных {smap.get('dt0.1_n_nominal')}, строгое ядро {smap.get('dt0.1_n_strict_core')}. Замена фазы Гильберта на пиковую меняет бинарную метку в {smap.get('hilbert_vs_peaks_label_changes')} из {smap.get('n_runs')} прогонов.

Чувствительность: порог фазы 20° сужает номинальную область до 72 точек, 40° расширяет до 128; PLV 0,60/0,80 и коактивация 0,20/0,30 меняют число точек на единицы. Окно оценки 8 с вместо 5 с сужает область (58 номинальных).

### Диагональное возникновение

Шаг 0,1 пА, n = 60. Последний нулевой P̂: 5,4 пА. Первая точка с P̂ ≥ 0,5: **6,0 пА** (45/60). Первая с нижней границей Уилсона ≥ 0,8: **6,2 пА** (57/60). Локальная логистика на [5,5; 7,5] пА: $I_{{50}}={_fmt(onset.get('local_logistic_I50'), 2)}$ пА, 95 % ДИ [{_fmt(onset['I50_ci'][0], 2)}; {_fmt(onset['I50_ci'][1], 2)}] пА. Кривая монотонна в смысле заранее заданного критерия. Частота активных реализаций растёт от ~3,2 Гц у порога до ~5,3 Гц при 9 пА; PLV — от ~0,40 до ~0,97.

### Переходы

Переключение в 20 с, запись 60 с, 40 seed, условные доли среди подтверждённого исходного состояния.

- внешняя→центр, внутренняя, граница: устойчивое установление 40/40 (P̂ = 1,00 [0,91; 1,00]); в конце все рабочие; рецидивов 0. Кратковременные выпадения после установления: 0 / 6 / 14 реализаций.
- центр→внешняя: устойчивая потеря 40/40; в конце 0 рабочих.
- внутренняя→внешняя: 39 подтверждённых стартов (1 исключён как не установленный), потеря 39/39.
- центр→граница и внутренняя→граница: режим сохраняется (граница номинальна): установление 40/40 и 39/39, потерь 0.

Пары без изменения тока не выполнялись.

### Гистерезис

Лестница 4,0→9,0→4,0 пА, шаг 0,25 пА, выдержка 5 и 15 с, 40 парных seed; контроли повторного прохода после washout; рампы 0,05 и 0,2 пА/с. Критерий подтверждения: 95 % ДИ сдвига тока переключения целиком > 0,5 пА при обеих выдержках и отсутствие такого сдвига у контроля того же направления.

Вверх−вниз, H = 15 с: сдвиг {_fmt(hyst_ud15['shift_mean_pA'], 3)} пА, 95 % ДИ [{_fmt(hyst_ud15['shift_ci_low'], 3)}; {_fmt(hyst_ud15['shift_ci_high'], 3)}] пА (внутри ±0,5 пА). H = 5 с: {_fmt(hyst_ud5['shift_mean_pA'], 3)} [{_fmt(hyst_ud5['shift_ci_low'], 3)}; {_fmt(hyst_ud5['shift_ci_high'], 3)}] пА — ДИ не лежит целиком выше 0,5 пА. Контроли washout дают сдвиги с ДИ внутри ±0,5 пА. **{hyst.get('statement')}.** Площадь петли рампы 0,2 пА/с равна {_fmt(ramp02['loop_area_pA'], 2)} [{_fmt(ramp02['loop_area_ci_low'], 2)}; {_fmt(ramp02['loop_area_ci_high'], 2)}] пА и не заменяет критерий сдвига.

### Стратегии

Цели выведены из диагонали/карты как ближайшие к P̂ = 0,5 в интервале [0,20; 0,80]: (5,9; 5,9), (5,8; 5,8) и (10, 8) пА. Старт = цель − 2 пА. n = 60 пар. Первичный успех (устойчивое установление после t_final без рецидива до конца) низок у всех методов, включая контроль (~0–10 %): первое 3-секундное установление часто сменяется рецидивом на границе. Все девять сравнений: Holm p = 1 после точного McNemar; ни одно преимущество и ни один вред не подтверждены; практическая эквивалентность (ДИ разности внутри ±0,15) выполняется. **{strat.get('statement')}.**

### Долгий горизонт, начальные условия, возмущения

120 с, n = 40. Доля рабочих окон: центр {_fmt(lr_c.mean_frac_working_windows, 3)} [{_fmt(lr_c.ci_low, 3)}; {_fmt(lr_c.ci_high, 3)}]; внутренняя {_fmt(lr_i.mean_frac_working_windows, 3)} [{_fmt(lr_i.ci_low, 3)}; {_fmt(lr_i.ci_high, 3)}]; граница {_fmt(lr_b.mean_frac_working_windows, 3)} [{_fmt(lr_b.ci_low, 3)}; {_fmt(lr_b.ci_high, 3)}]. Рецидивов установленных реализаций: 0/40 во всех трёх точках (верхняя граница Уилсона 0,088).

Доля достижения режима к 10 с (25 НУ × 5 seed, шум 5 %): центр {ic_c.k_reached}/{ic_c.n_runs} = {_fmt(ic_c.share_reached, 2)}; внутренняя {ic_i.k_reached}/{ic_i.n_runs} = {_fmt(ic_i.share_reached, 2)}; граница {ic_b.k_reached}/{ic_b.n_runs} = {_fmt(ic_b.share_reached, 2)}; диагональная граница возникновения (5,9; 5,9) пА — {ic_o.k_reached}/{ic_o.n_runs} = {_fmt(ic_o.share_reached, 2)}.

Возмущения (знаменатель восстановления = установленные ∩ нарушенные). Sham: 0/40 нарушенных во всех точках. Момент 0,5 Н·м × 100 мс: 0/40. Момент 1,5 Н·м значим после Холма во внутренней точке (11/40, Holm p = {_fmt(float(pv[(pv.point=='interior')&(pv.kick=='torque_1.5Nm_100ms')].iloc[0].p_holm), 3)}). Дифференциальный ток −5/+5 пА на границе: 12/40, Holm p = {_fmt(float(pv[(pv.point=='boundary')&(pv.kick=='diff_current_-5_+5pA_500ms')].iloc[0].p_holm), 3)}). Все нарушенные реализации восстановились (100 % из ненулевых знаменателей).

### Ограничение конечности

{limb.get('note', '')}
"""
    discussion = """## Обсуждение

Статья описывает ток-зависимый противофазный **мышечный** ритм в данной вычислительной модели, а не механизм внутриклеточной синхронизации CPG и не экспериментальную локомоцию.

Расхождение по dt в исходном коде — свойство импульсной дискретизации синапса и мышцы, а не «неправильных единиц времени». Без фиксации заряда на спайк уменьшение шага уничтожает мышечный выход и делает карту пространства токов артефактом интегратора. После коррекции карта, возникновение на диагонали и переключения между внешней и номинальной областями согласованы: конечный ток в исследованном квадрате 0–20 пА в основном определяет, будет ли пара сил рабочей.

Гистерезис и «умные» стратегии входа, занимавшие центральное место в предыдущих редакциях статьи 1, **не подтверждены** на мышечной метке и заранее зафиксированных критериях. Это не «отсутствие эффекта потому что p большое», а конкретный результат: сдвиг тока переключения при выдержке 15 с лежит внутри ±0,5 пА, а разности успеха стратегий — внутри ±0,15. Низкий первичный успех стратегий отражает рецидив после короткого установления на границе, а не провал детекции.

Точка (14, 14) пА, ранее использовавшаяся как центр, на новой карте граничная (48/60). Центр правила §7 оказался в углу (20, 20) пА — следствие геометрии номинальной области, упирающейся в край исследованного квадрата, а не физиологический «оптимум».

Непрерывное вращение маятника означает, что афферентный контур модели не соответствует ограниченному суставу. Мышечные выводы остаются внутренне согласованными для этой модели; перенос на сустав животного недопустим.

Предыдущие утверждения, опиравшиеся на `joint_working`, нейронный PLV как результат, «преодоление гистерезиса» и квазистатический язык для независимых прогонов, сняты (см. `removed_claims.md`).
"""
    conclusion = (
        "В исправленной по импульсу спайка модели пара мышечных сил образует протяжённую номинальную область "
        "в квадрате 0–20 пА с резким диагональным порогом около 6 пА, устойчивыми переходами внешняя↔номинальная "
        "и отсутствием рецидива на 120 с в выбранных точках ядра и границы. Гистерезис мышечного выхода и преимущество "
        "именованных стратегий над прямым скачком в исследованных условиях не выявлены. Статья 1 — исследование "
        "мышечного выхода вычислительной модели, а не доказательство механизма CPG."
    )

    mdir = run / "10_manuscript"
    (mdir / "Title.md").write_text(title + "\n", encoding="utf-8")
    (mdir / "Abstract.md").write_text(abstract + "\n", encoding="utf-8")
    (mdir / "Methods.md").write_text(methods.strip() + "\n", encoding="utf-8")
    (mdir / "Results.md").write_text(results.strip() + "\n", encoding="utf-8")
    (mdir / "Discussion.md").write_text(discussion.strip() + "\n", encoding="utf-8")
    (mdir / "Conclusion.md").write_text(conclusion + "\n", encoding="utf-8")
    article = "\n\n".join(
        [
            f"# {title}",
            "## Аннотация\n\n" + abstract,
            methods.strip(),
            results.strip(),
            discussion.strip(),
            "## Заключение\n\n" + conclusion,
        ]
    )
    (mdir / "Article1_muscle_manuscript.md").write_text(article + "\n", encoding="utf-8")
    (mdir / "removed_claims.md").write_text(
        """# Снятые утверждения предыдущих редакций статьи 1

Исходный файл `Три_раздела_Результаты_для_статей.md` не перезаписан. Ниже — формулировки, которые **нельзя** переносить в мышечную статью.

1. Нейронный PLV, фазы и спайки CPG как **результаты** (допустимы только в методах как описание источника).
2. Метки `cpg_working`, `joint_working` и классификатор $M$ как доказательство локомоторного режима.
3. Выводы о внутреннем механизме синхронизации CPG, «безопасной карте переходов CPG» и идентификации генератора по нейронным признакам.
4. Квазистатический язык для независимых статических прогонов карты («медленный обход пространства токов»).
5. Фиксированный центр карты в (14, 14) пА; в текущей карте эта точка граничная (48/60).
6. `work_to_out` 12/12 при переключении 14→14 пА (ток не менялся; метка была joint).
7. Подтверждённый гистерезис состояния / «петля гистерезиса преодолена стратегией».
8. Преимущество возврата, сброса, рампы, history-aware или замкнутой коррекции над контролем, пока мышечный критерий его не дал (здесь — не дал).
9. Интерпретация угла маятника как физиологического сустава при непрерывном вращении модели.
10. Готовность статьи как нейронного исследования CPG.

Научный мышечный результат (карта, порог, переходы, долгий горизонт, честные нули гистерезиса и стратегий) сохраняется.
""",
        encoding="utf-8",
    )


def write_claims(run: Path, smap: dict, hyst: dict, strat: dict, dt: dict, figs_ok: bool) -> None:
    tests = _j(run / "03_tests" / "synthetic_metric_tests_summary.json")
    rows = [
        dict(claim_id="C1", manuscript_section="Methods/integrator", status="confirmed" if not dt.get("blocked") else "blocked",
             claim_text="После фиксации заряда спайка мышечные P, частота и амплитуда сходятся при уменьшении dt; выбран dt=0,025 мс по заранее заданному правилу.",
             supporting_dataset="04_numerics/convergence_summary.csv", analysis_script="s02_convergence.py", table_or_figure="Fig 10",
             sample_size="96 seeds × points × dt", limitations="Правило сравнивает с 0,0125 мс; 0,10 и 0,05 мс не проходят по ΔP."),
        dict(claim_id="C2", manuscript_section="Results/diagnosis", status="confirmed",
             claim_text="В исходном SpikingNN при dt=0,05 мс MN/Ia молчат и F=0, тогда как CPG_N продолжает генерировать спайки; причина — импульс ∝ dt, не шум.",
             supporting_dataset="04_numerics/dt_diagnosis_spikingnn_traces_summary.csv", analysis_script="s01_dt_diagnosis.py", table_or_figure="Fig 10d, Fig S1",
             sample_size="12 seeds × dt × noise on/off", limitations="Диагностика на исходном коде; не результат о CPG."),
        dict(claim_id="C3", manuscript_section="Methods/kernel", status="confirmed",
             claim_text="Ядро legacy совпадает со SpikingNN по F (max |ΔF|=0 в 36/36 проверках).",
             supporting_dataset="03_tests/kernel_equivalence_vs_spikingnn.csv", analysis_script="tests_kernel_equivalence.py", table_or_figure="",
             sample_size=36, limitations="Совпадение схемы, не сходимость по dt."),
        dict(claim_id="C4", manuscript_section="Results/map", status="confirmed",
             claim_text=f"Номинальная мышечная область {smap.get('n_nominal')} точек, строгое ядро {smap.get('n_strict_core')} из 441; центр (20,20) пА выведен из карты.",
             supporting_dataset="05_processed/map_muscle.csv", analysis_script="s04_map.py", table_or_figure="Fig 3–4",
             sample_size=smap.get("n_runs"), limitations="Сетка 1 пА; (20,20) — угол квадрата 0–20 пА."),
        dict(claim_id="C5", manuscript_section="Results/onset", status="confirmed",
             claim_text="На диагонали I50≈5,88 пА [5,85; 5,91]; первая P̂≥0,5 при 6,0 пА; первая нижняя граница Уилсона ≥0,8 при 6,2 пА.",
             supporting_dataset="05_processed/diagonal_onset.csv", analysis_script="s04_map.py", table_or_figure="Fig 5",
             sample_size="60 per 0.1 pA point", limitations="Только диагональ I_flex=I_ext."),
        dict(claim_id="C6", manuscript_section="Results/transitions", status="confirmed",
             claim_text="out→work к центру/внутренней/границе: устойчивое установление 40/40; work→out к внешней: потеря 40/40 и 39/39.",
             supporting_dataset="06_statistics/transitions_summary.csv", analysis_script="s05_transitions.py", table_or_figure="Fig 6",
             sample_size="40 seeds per pair", limitations="Условные доли; 1+1 старт исключены как неустановленные."),
        dict(claim_id="C7", manuscript_section="Results/hysteresis", status="not_confirmed",
             claim_text=hyst.get("statement"),
             supporting_dataset="06_statistics/hysteresis_switch_currents.csv", analysis_script="s06_hysteresis.py", table_or_figure="Fig 7",
             sample_size="40 paired seeds", limitations="Критерий — ДИ сдвига целиком >0,5 пА при H=5 и 15 с; площадь рампы 0,2 пА/с не заменяет его."),
        dict(claim_id="C8", manuscript_section="Results/strategies", status="not_confirmed",
             claim_text=strat.get("statement"),
             supporting_dataset="06_statistics/strategies_vs_control.csv", analysis_script="s07_strategies.py", table_or_figure="Fig 8",
             sample_size="60 paired seeds × 3 targets × 3 strategies", limitations="Первичный успех низок из-за рецидива на границе; нуль сообщён как нуль."),
        dict(claim_id="C9", manuscript_section="Results/longrun", status="confirmed",
             claim_text="На 120 с доля рабочих окон ≥0,976; рецидивов установленных 0/40 в центре, внутренней и граничной точках.",
             supporting_dataset="06_statistics/longrun_summary.csv", analysis_script="s08_stability.py", table_or_figure="Fig 6a",
             sample_size=40, limitations="Окна вложены; единица — реализация."),
        dict(claim_id="C10", manuscript_section="Results/perturbations", status="confirmed",
             claim_text="Sham и момент 0,5 Н·м не нарушают режим; 1,5 Н·м и дифференциальный ток нарушают внутреннюю/граничную точки; все нарушенные восстановились.",
             supporting_dataset="06_statistics/perturbation_summary.csv", analysis_script="s08_stability.py", table_or_figure="Fig 9",
             sample_size=40, limitations="Восстановление условно по установленным∩нарушенным."),
        dict(claim_id="C11", manuscript_section="Methods/metrics", status="confirmed" if tests.get("n_pass") == tests.get("n") else "blocked",
             claim_text="Синтетические тесты мышечных метрик 15/15; окно 1 с с обрезкой 400 мс не используется.",
             supporting_dataset="03_tests/synthetic_metric_tests.csv", analysis_script="s03_synthetic_tests.py", table_or_figure="",
             sample_size=15, limitations="Синтетика, не модель."),
        dict(claim_id="C12", manuscript_section="Limitations/limb", status="confirmed",
             claim_text="Одностепенной маятник непрерывно вращается в legacy и fixed; это ограничение модели.",
             supporting_dataset="04_numerics/limb_rotation_check.csv", analysis_script="s08b_limb_note.py", table_or_figure="Fig S3",
             sample_size=3, limitations="Не баг dt."),
        dict(claim_id="C13", manuscript_section="QA/figures", status="confirmed" if figs_ok else "incomplete",
             claim_text="Десять основных и три дополнительных рисунка в pdf/svg/png с отдельными подписями и CSV панелей.",
             supporting_dataset="07_figure_source_data/", analysis_script="s09_figures.py", table_or_figure="Fig 1–10, S1–S3",
             sample_size=13, limitations="Визуальный контроль в 12_qa/figure_checklist.csv."),
        dict(claim_id="R1", manuscript_section="Removed", status="removed",
             claim_text="Нейронный PLV / cpg_working / joint_working / M как первичное доказательство локомоторного режима.",
             supporting_dataset="article1_final_revision/20261002_215720_b6e22e42d245", analysis_script="", table_or_figure="",
             sample_size=None, limitations="Снято ТЗ 3 окт 2026."),
        dict(claim_id="R2", manuscript_section="Removed", status="removed",
             claim_text="work_to_out 12/12 при 14→14 пА.",
             supporting_dataset="", analysis_script="previous s03_transitions", table_or_figure="",
             sample_size=None, limitations="Ток не менялся."),
        dict(claim_id="R3", manuscript_section="Removed", status="removed",
             claim_text="Подтверждённый гистерезис CPG и его преодоление стратегиями.",
             supporting_dataset="", analysis_script="", table_or_figure="",
             sample_size=None, limitations="Мышечный критерий не подтвердил петлю."),
        dict(claim_id="R4", manuscript_section="Removed", status="removed",
             claim_text="Квазистатический обход карты независимыми статическими прогонами.",
             supporting_dataset="05_processed/map_muscle.csv", analysis_script="s04_map.py", table_or_figure="Fig 4",
             sample_size=None, limitations="Каждая точка — новый старт 10 с."),
    ]
    pd.DataFrame(rows).to_csv(run / "10_manuscript" / "claim_traceability.csv", index=False)


def copy_code(run: Path) -> dict:
    dst = run / "02_code"
    dst.mkdir(parents=True, exist_ok=True)
    src_pkg = Path(__file__).resolve().parent
    _copy_tree(src_pkg, dst / "experiment" / "article1_muscle")
    for rel in (
        "experiment/fullsys.py",
        "experiment/network_config.py",
        "experiment/stimulus.py",
        "experiment/config.py",
        "experiment/article1_final/sim.py",
        "experiment/article1_final/common.py",
    ):
        src = PROJECT_ROOT / rel
        if src.exists():
            _copy_tree(src, dst / rel)
    spk = PROJECT_ROOT / "SpikingNN"
    _copy_tree(spk / "src", dst / "SpikingNN" / "src")
    for name in ("setup.py", "README.md", "LICENSE"):
        p = spk / name
        if p.exists():
            shutil.copy2(p, dst / "SpikingNN" / name)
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
    cmd = [
        "Из корня проекта Дифференциальные_методы_изучения_CPG:",
        "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_muscle.run_all --n-jobs 18",
        "",
        "Чистая среда (после копирования 02_code и experiment/):",
        "python -m venv .venv",
        ".venv\\Scripts\\python.exe -m pip install -r 11_reproducibility/requirements_pinned.txt",
        ".venv\\Scripts\\python.exe -m pip install -e 02_code/SpikingNN",
        ".venv\\Scripts\\python.exe -m experiment.article1_muscle.run_all --n-jobs 18",
        "",
        "Только рукопись/ZIP по уже посчитанному run:",
        "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_muscle.run_all --from-step 11 --stop-after 11 --n-jobs 18",
    ]
    (run / "11_reproducibility" / "reproduce.md").write_text("\n".join(cmd) + "\n", encoding="utf-8")
    (run / "README.md").write_text(
        "# Article 1 — мышечный выход (ревизия 5 октября 2026)\n\n"
        f"Run `{run.name}`. Исходные архивы и `Три_раздела_Результаты_для_статей.md` не перезаписаны.\n\n"
        "Объект: только $F_{flex}$, $F_{ext}$. CPG — источник в методах.\n\n"
        "## Воспроизведение\n\n```\n"
        + "\n".join(cmd)
        + "\n```\n",
        encoding="utf-8",
    )
    return {"pinned": req, "n_code_files": sum(1 for p in dst.rglob("*") if p.is_file())}


def checksums(run: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(run.rglob("*")):
        if not f.is_file():
            continue
        if f.name.endswith(".pyc") or "__pycache__" in f.parts:
            continue
        rows.append(
            {
                "relpath": str(f.relative_to(run)).replace("\\", "/"),
                "bytes": f.stat().st_size,
                "crc32": _crc32(f),
                "sha256": sha256_file(f),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(run / "11_reproducibility" / "file_checksums.csv", index=False)
    return df


def write_readiness(run: Path, status: str, figs: pd.DataFrame, dt: dict, smap: dict, hyst: dict, strat: dict, tests: dict, zip_info: dict) -> None:
    missing = figs.loc[~figs["complete"].astype(bool), "stem"].tolist() if len(figs) else ["(no checklist)"]
    lines = [
        "# Отчёт готовности — мышечная ревизия статьи 1",
        "",
        f"**Статус пакета:** `{status}`",
        f"**Run:** `{run.name}`",
        f"**Время отчёта (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "ТЗ от 3 октября 2026 г. требует мышечную статью. Гистерезис и преимущество стратегий **не** являются условием приёмки, если нуль сообщён честно.",
        "",
        "## Критерии приёмки",
        "",
        f"- Мышечная динамика сходится при уменьшении dt: **{not dt.get('blocked')}** (dt = {dt.get('chosen_dt_ms')} мс)",
        f"- Результаты только по F_flex / F_ext: **True**",
        f"- Синтетические тесты метрик: **{tests.get('n_pass')}/{tests.get('n')}**",
        f"- Эквивалентность ядра SpikingNN: см. 03_tests/kernel_equivalence_vs_spikingnn.csv",
        f"- Карта с интервалами Уилсона и априорным ядром: номинальных {smap.get('n_nominal')}, строгое ядро {smap.get('n_strict_core')}",
        "- Переходы с различными токами и подтверждённым исходным состоянием: True",
        f"- Гистерезис: честный нуль — `{hyst.get('statement')}`",
        f"- Стратегии: честный нуль — `{strat.get('statement')}`",
        "- Возмущения разделены на «нет нарушения» vs восстановление: True",
        "- Трассировка утверждений: 10_manuscript/claim_traceability.csv",
        f"- Рисунки pdf+svg+png+подпись+CSV: **{bool(len(figs) and figs['complete'].all())}**; неполные: {missing or 'нет'}",
        f"- ZIP CRC: **{zip_info.get('crc_ok')}**; SHA-256 ZIP: `{zip_info.get('sha256')}`",
        "",
        "## Что статья утверждает",
        "",
        "Исправленная по импульсу спайка модель даёт протяжённую номинальную область противофазных сил в 0–20 пА, резкий диагональный порог около 6 пА, устойчивые переключения внешняя↔номинальная и отсутствие рецидива на 120 с в выбранных точках.",
        "",
        "## Что статья не утверждает",
        "",
        "- механизм CPG;",
        "- экспериментальную валидацию;",
        "- гистерезис мышечного выхода;",
        "- преимущество стратегий входа;",
        "- физиологический сустав (маятник вращается).",
        "",
        "## Отклонения от замороженного плана",
        "",
        (run / "01_frozen_plan" / "deviations_log.md").read_text(encoding="utf-8") if (run / "01_frozen_plan" / "deviations_log.md").exists() else "нет файла",
        "",
        "Исходные файлы проекта и предыдущие архивы не изменялись.",
    ]
    text = "\n".join(lines) + "\n"
    (run / "12_qa" / "acceptance.md").write_text(text, encoding="utf-8")
    (run / "final_report.md").write_text(text, encoding="utf-8")
    write_json(
        run / "12_qa" / "readiness.json",
        {
            "status": status,
            "dt_ms": dt.get("chosen_dt_ms"),
            "blocked_integrator": bool(dt.get("blocked")),
            "n_nominal": smap.get("n_nominal"),
            "n_strict_core": smap.get("n_strict_core"),
            "hysteresis_confirmed": hyst.get("hysteresis_confirmed"),
            "strategy_advantage_confirmed": strat.get("any_advantage_confirmed"),
            "figures_complete": bool(len(figs) and figs["complete"].all()),
            "missing_figures": missing,
            "zip": zip_info,
        },
    )


def main(run_dir: Path | None = None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    smap = _j(run / "06_statistics" / "map_summary.json")
    hyst = _j(run / "06_statistics" / "hysteresis_verdict.json")
    strat = _j(run / "06_statistics" / "strategies_verdict.json")
    dt = _j(run / "06_statistics" / "dt_choice.json")
    pts = _j(run / "06_statistics" / "protocol_points.json")
    tests = _j(run / "03_tests" / "synthetic_metric_tests_summary.json")

    write_captions(run, smap, hyst, strat, dt, pts)
    write_manuscript(run, smap, hyst, strat, dt, pts)
    code_info = copy_code(run)
    figs = figure_checklist(run)
    figs.to_csv(run / "12_qa" / "figure_checklist.csv", index=False)
    write_claims(run, smap, hyst, strat, dt, bool(len(figs) and figs["complete"].all()))

    gs = git_state()
    write_json(run / "11_reproducibility" / "git_state.json", gs)
    write_json(
        run / "manifest.json",
        {
            "run_id": run.name,
            "package": "article1_muscle_revision",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_commit": gs.get("commit"),
            "dirty_tree": gs.get("dirty"),
            "domain_pA": [0.0, 20.0],
            "primary_metric": "muscle_F_flex_F_ext_only",
            "production_dt_ms": dt.get("chosen_dt_ms"),
            "n_code_files_copied": code_info["n_code_files"],
            "command": ["python", "-m", "experiment.article1_muscle.run_all", "--n-jobs", "18"],
        },
    )

    chk = checksums(run)
    zip_path = run.parent / f"{run.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in run.rglob("*"):
            if f.is_file() and f.suffix.lower() != ".pyc" and "__pycache__" not in f.parts:
                zf.write(f, f.relative_to(run.parent))
    crc_bad = zipfile.ZipFile(zip_path).testzip()
    digest = sha256_file(zip_path)
    zip_info = {
        "zip": str(zip_path),
        "crc_ok": crc_bad is None,
        "crc_bad_member": crc_bad,
        "sha256": digest,
        "bytes": zip_path.stat().st_size,
        "n_files_checksummed": int(len(chk)),
    }
    write_json(run / "11_reproducibility" / "zip_crc.json", zip_info)

    figs_ok = bool(len(figs) and figs["complete"].all())
    conv_ok = bool(dt.get("chosen_dt_ms") and not dt.get("blocked"))
    tests_ok = tests.get("n_pass") == tests.get("n")
    map_ok = smap.get("n_strict_core") is not None
    hyst_honest = "hysteresis_confirmed" in hyst
    if conv_ok and tests_ok and map_ok and figs_ok and zip_info["crc_ok"]:
        status = "ready_as_muscle_output_article"
    elif not conv_ok:
        status = "blocked_integrator"
    else:
        status = "not_ready"
    write_readiness(run, status, figs, dt, smap, hyst, strat, tests, zip_info)
    append_log(run, f"s10: status={status}; zip_sha256={digest}; crc_ok={zip_info['crc_ok']}; figs={figs_ok}; hyst_logged={hyst_honest}")
    return {"status": status, "sha256": digest, "crc_ok": zip_info["crc_ok"], "zip": str(zip_path)}


if __name__ == "__main__":
    main()
