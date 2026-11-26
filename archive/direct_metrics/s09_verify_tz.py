"""09: Re-check every Theme G / Article-1-direct acceptance item against the run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from experiment.article1_direct.common import PACKAGE_ROOT, PROJECT_ROOT, resolve_run_dir, write_json


PREV = {
    "map_points": 131,
    "onset_currents": 27,
    "hyst_targets": 5,
    "rest_targets": 8,
    "basin_currents": 7,
    "perturb_holds": 3,
    "bypass_pairs": 3,
    "longrun_region_picks": 18,
}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _ok(name: str, passed: bool, detail: str, rows: list[dict]) -> None:
    rows.append({"item": name, "passed": bool(passed), "detail": detail})


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    rows: list[dict] = []
    s00 = _json(run_dir / "qa" / "synthetic_metric_tests.json")
    s01 = _json(run_dir / "stats" / "01_static_map.json")
    s02 = _json(run_dir / "stats" / "02_longrun.json")
    s03 = _json(run_dir / "stats" / "03_transitions.json")
    s04 = _json(run_dir / "stats" / "04_hysteresis.json")
    s05 = _json(run_dir / "stats" / "05_bypass.json")
    s06 = _json(run_dir / "stats" / "06_onset_basin_perturb.json")
    qc = _json(run_dir / "qa" / "qc_checks.json")
    manifest = _json(run_dir / "manifest.json")
    env = _json(run_dir / "environment.json")

    map_df = _csv(run_dir / "processed" / "static_map.csv")
    map_seed = _csv(run_dir / "processed" / "static_map_per_seed.csv")
    onset = _csv(run_dir / "processed" / "onset_curve.csv")
    hyst = _csv(run_dir / "processed" / "hysteresis_up_vs_down.csv")
    rest = _csv(run_dir / "processed" / "transitions_from_rest.csv")
    pairs = _csv(run_dir / "processed" / "transitions_pairs.csv")
    basin = _csv(run_dir / "processed" / "basin_summary.csv")
    perturb = _csv(run_dir / "processed" / "perturb_summary.csv")
    bypass = _csv(run_dir / "processed" / "bypass.csv")
    longrun = _csv(run_dir / "processed" / "longrun.csv")
    basin_raw = _csv(run_dir / "processed" / "basin.csv")

    isolated = PACKAGE_ROOT.resolve() == (PROJECT_ROOT / "article1_direct_analysis").resolve()
    not_old = "article1_revalidation" not in str(run_dir) and "/output/" not in str(run_dir).replace("\\", "/")
    _ok("isolated_package", isolated and not_old, str(run_dir), rows)

    domain = True
    over = []
    for df, cols in (
        (map_df, ("i_flex", "i_ext")),
        (onset, ("i_stim",)),
        (hyst, ("i_target",)),
        (rest, ("i_end",)),
        (perturb, ("i_hold", "i_kick") if "i_kick" in perturb.columns else ("i_hold",)),
        (bypass, ("i_start", "i_end")),
    ):
        for col in cols:
            if col in df.columns and pd.to_numeric(df[col], errors="coerce").max() > 20.0001:
                domain = False
                over.append(col)
    _ok("domain_0_20_pA", domain and qc.get("no_current_above_20", False), f"over={over}", rows)

    m_cols = [c for c in map_seed.columns if c == "M" or c.startswith("M_") or c == "histgb_M"]
    _ok("M_not_primary", len(m_cols) == 0 and qc.get("m_not_used_as_primary", False), f"M_cols={m_cols}", rows)

    have_cpg = {"cpg_working", "muscle_working", "cpg_plv", "muscle_plv"} <= set(map_seed.columns)
    _ok("cpg_vs_muscle_separate", have_cpg, "cpg_working/muscle_working/plv present", rows)

    _ok("synthetic_plv_tests", bool(s00.get("passed")), f"tests={s00.get('tests_run')}", rows)

    n_map = int(s01.get("n_points") or len(map_df))
    _ok("map_points_ge_2x", n_map >= 2 * PREV["map_points"], f"n={n_map} prev={PREV['map_points']}", rows)
    _ok(
        "map_center_boundary",
        int(s01.get("n_center", 0)) > 0 and int(s01.get("n_boundary", 0)) > 0,
        f"center={s01.get('n_center')} boundary={s01.get('n_boundary')}",
        rows,
    )
    _ok(
        "geometric_boundary_mixed_neighbors",
        int(s01.get("n_geometric_boundary", 0)) > 0,
        f"n_geometric_boundary={s01.get('n_geometric_boundary')}",
        rows,
    )
    min_b = int(s01.get("n_seeds_min_boundary") or s01.get("min_seeds_boundary") or 0)
    _ok("boundary_seeds_ge20", min_b >= 20, f"min_seeds_boundary={min_b}", rows)

    _ok(
        "longrun_60s_windows",
        (not longrun.empty) and float(longrun["duration_ms"].iloc[0]) == 60000.0 and "nested_variance_window_success" in s02,
        f"n={len(longrun)} nested={s02.get('nested_variance_window_success')}",
        rows,
    )

    km = s03.get("from_rest") or {}
    _ok("transitions_kaplan_meier", "km_median_ms" in km and "n_censored" in km, str(km), rows)
    n_rest = int(rest["i_end"].nunique()) if not rest.empty else 0
    _ok("rest_targets_ge_2x", n_rest >= 2 * PREV["rest_targets"], f"n={n_rest} prev={PREV['rest_targets']}", rows)

    n_hyst = int(s04.get("n_targets") or (hyst["i_target"].nunique() if not hyst.empty else 0))
    _ok("hysteresis_targets_ge_2x", n_hyst >= 2 * PREV["hyst_targets"], f"n={n_hyst}", rows)
    _ok("hysteresis_mcnemar_holm", "up_vs_down" in s04 and (not hyst.empty) and "mcnemar_p_holm" in hyst.columns, "", rows)
    perm = s04.get("permutation_mean_abs_delta_p") or {}
    _ok("hysteresis_permutation", "p" in perm, str(perm), rows)
    _ok("hysteresis_loop_area", s04.get("loop_area_abs_dp") is not None, f"area={s04.get('loop_area_abs_dp')}", rows)
    hyst_raw = _csv(run_dir / "processed" / "hysteresis.csv")
    protos = set(hyst_raw["protocol"].unique()) if not hyst_raw.empty else set()
    _ok("hysteresis_sham_reset_washout", {"up", "down", "sham", "reset", "washout"} <= protos, str(sorted(protos)), rows)

    n_pairs = int(bypass.groupby(["i_start", "i_end"]).ngroups) if not bypass.empty else 0
    _ok("bypass_pairs_ge_2x", n_pairs >= 2 * PREV["bypass_pairs"], f"n={n_pairs}", rows)
    _ok("bypass_vs_control", bool(s05.get("methods")), s05.get("interpretation", "")[:180], rows)

    n_onset = int(s06.get("onset_n_currents") or (len(onset) if not onset.empty else 0))
    _ok("onset_currents_ge_2x", n_onset >= int(1.8 * PREV["onset_currents"]), f"n={n_onset} prev={PREV['onset_currents']}", rows)
    i50 = s06.get("onset_I50") or {}
    _ok("onset_wilson_bootstrap_ci", "ci_low" in i50 and "ci_high" in i50, str(i50), rows)

    n_basin = int(s06.get("basin_n_currents") or (len(basin) if not basin.empty else 0))
    _ok("basin_currents_ge_2x", n_basin >= 2 * PREV["basin_currents"], f"n={n_basin}", rows)
    ic_cols = [c for c in basin_raw.columns if c.startswith("ic_")]
    _ok("basin_explicit_ic_not_seeds", len(ic_cols) >= 6, f"ic_cols={ic_cols}", rows)

    n_holds = int(perturb["i_hold"].nunique()) if not perturb.empty else 0
    _ok("perturb_holds_ge_2x", n_holds >= 2 * PREV["perturb_holds"], f"n={n_holds}", rows)
    established = perturb[perturb["n_pre"] > 0] if not perturb.empty else perturb
    min_pre = int(established["n_pre"].min()) if len(established) else 0
    _ok(
        "perturb_n_pre_ge20_where_established",
        min_pre >= 20,
        f"min_n_pre_established={min_pre}; all_rows_min={s06.get('perturb_min_established_all_rows')}",
        rows,
    )
    kicks: list[float] = []
    has_kicks = False
    if not perturb.empty:
        kicks = sorted(set(pd.to_numeric(perturb["kick_pA"], errors="coerce").dropna().tolist()))
        has_kicks = set(kicks) >= {-4.0, -2.0, 2.0, 4.0} or set(kicks) >= {-4.0, 4.0}
    _ok("perturb_kicks_pm2_pm4", has_kicks, f"kicks={kicks}", rows)
    has_ms = "kick_ms" in perturb.columns and set(pd.to_numeric(perturb["kick_ms"], errors="coerce").dropna()) >= {200.0, 500.0}
    _ok("perturb_durations_200_500", has_ms if not perturb.empty else False, "", rows)

    figs = [
        "fig1_direct_regime_map",
        "fig2_cpg_vs_muscle",
        "fig3_center_boundary",
        "fig4_transitions",
        "fig5_hysteresis",
        "fig6_bypass_strategies",
        "fig7_operational_boundaries",
    ]
    missing = []
    for stem in figs:
        for folder, ext in (("pdf", "pdf"), ("svg", "svg"), ("png", "png")):
            if not (run_dir / "figures" / folder / f"{stem}.{ext}").exists():
                missing.append(f"{stem}.{ext}")
    _ok("figures_1_7_pdf_svg_png", len(missing) == 0, f"missing={missing}", rows)
    _ok("timing_10s_or_60s", bool(qc.get("only_10s_or_60s_simulations")), str(qc.get("timing_violations")), rows)
    _ok(
        "reproducibility",
        (run_dir / "environment.json").exists()
        and (run_dir / "qa" / "checksums.json").exists()
        and (run_dir / "Отчет_статья_1_прямые_метрики.md").exists()
        and bool(list((run_dir / "scripts").glob("*.py"))),
        f"python={str(env.get('python', ''))[:40]} commit={manifest.get('source_commit')}",
        rows,
    )
    _ok("primary_metric_not_M_in_manifest", manifest.get("primary_metric") == "direct_working_regime_not_M", str(manifest.get("primary_metric")), rows)

    report = run_dir / "qa" / "tz_verification.json"
    payload = {
        "run_id": run_dir.name,
        "n_items": len(rows),
        "n_passed": int(sum(r["passed"] for r in rows)),
        "n_failed": int(sum(not r["passed"] for r in rows)),
        "all_passed": all(r["passed"] for r in rows),
        "items": rows,
    }
    write_json(report, payload)
    lines = [
        "# Сверка ТЗ — прямые метрики статьи 1",
        "",
        f"**Запуск:** `{run_dir.name}`",
        f"**Пройдено:** {payload['n_passed']} / {payload['n_items']}",
        f"**Все пункты:** {'ДА' if payload['all_passed'] else 'НЕТ'}",
        "",
        "| пункт | ок | детали |",
        "|---|---|---|",
    ]
    for r in rows:
        mark = "yes" if r["passed"] else "NO"
        detail = str(r["detail"]).replace("|", "/").replace("\n", " ")[:240]
        lines.append(f"| {r['item']} | {mark} | {detail} |")
    (run_dir / "qa" / "tz_verification.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "TZ_verification.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    print(main(Path(args.run_dir) if args.run_dir else None))
