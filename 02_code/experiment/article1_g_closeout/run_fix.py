"""TZ 14.10.2026 19:29: patch 155415 into a new run_id. Do not overwrite source ZIPs."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from experiment.article1_g_closeout import (
    qa_negative, s00_setup, s03b_fixsig_dt, s06_figures, s07_manuscript, s08_verify, s09_package,
)
from experiment.article1_g_closeout.common import (
    CODE_VERSION, F05_PANELS, N_JOBS_MAP, SRC_RUN, append_log, write_json,
)
from experiment.article1_g_closeout.paths import rel_trace
from experiment.article1_g_closeout.s00_setup import set_current_run
from experiment.article1_g_closeout.s09_package import _link_tree
from experiment.article1_g_closeout.stats import apply_holm_by_protocol
from experiment.article1_g_closeout import rebuild_analysis


DEVIATIONS = """# Deviations from analysis_plan_frozen.md

The frozen plan file itself is unchanged. This log records how the 19:29 correction uses it.

1. **Source archives.** The plan names the three `20261013_184224_*` ZIPs as the original closeout inputs. This correction treats the three `20261014_155415_*` ZIPs as the immutable transferred package to be fixed. Effect: tables and traces are copied from 155415, not re-derived from 184224. Scientific map/factorial numbers are those of 155415 unless a justified recompute is listed in changes_and_claims.md.

2. **Main F05 cycle window.** The plan requires cycle summaries after 400 ms, not a 12-cycle cap. Main F05 is limited to cycle_index 0–11 so that n_runs equals the full sample on every drawn point. Longer declining-n dynamics are in supplement `figF05_cycles_long` and are not mixed into F05. Effect: no change to early_C, Holm, or map claims.

3. **Additional dt at (42,42), σ=(1.8,1.8), n=200.** The plan already forbids a causal “current-only” claim for relative_noise and requires a fixed-σ series. This TZ adds the production-step dt check at the (42,42) endpoint with that σ. If it fails frozen TOL, the current-only numerical claim at the production step is not made. (36,36) relative is reused only because relative σ at |I|=36 is (1.8,1.8) with the same √(DT_REF/dt) scale.

4. **Holm families.** The plan already required Holm within protocol. Implementation now excludes undefined p from family size instead of substituting p=1. Effect: fixed-σ p_Holm change to the two-member family; 95% CIs of mean differences remain descriptive.

No spikes, limb, hysteresis, or new biological mechanism claims were added.
"""


def copy_tables(src: Path, dst: Path) -> None:
    skip = {"traces", "__pycache__"}
    for item in src.iterdir():
        if item.name in skip:
            continue
        dest = dst / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(item, dest)


def relativize_all_csv_paths(run: Path) -> int:
    n = 0
    pathish = ("path", "trace", "file", "npz")
    for csvp in run.rglob("*.csv"):
        if "__pycache__" in csvp.parts or "02_code" in csvp.parts:
            continue
        try:
            df = pd.read_csv(csvp, low_memory=False)
        except Exception:
            continue
        changed = False
        for col in df.columns:
            cl = str(col).lower()
            if not (cl.endswith(pathish) or col in ("trace", "cycles_path", "source_file")):
                continue
            if col == "cycles_path":
                if df[col].astype(str).str.len().max() > 0:
                    df[col] = ""
                    changed = True
                continue
            new = []
            col_changed = False
            for v in df[col].tolist():
                if not isinstance(v, str) or not v.strip() or v.lower() in ("nan", "none"):
                    new.append(v)
                    continue
                r = rel_trace(v)
                if r != v:
                    col_changed = True
                new.append(r)
            if col_changed:
                df[col] = new
                changed = True
        if changed:
            df.to_csv(csvp, index=False)
            n += 1
    return n


def blank_cycles_path(run: Path) -> None:
    relativize_all_csv_paths(run)


def recalc_holm(run: Path) -> None:
    cpath = run / "06_statistics" / "switch_early_contrasts.csv"
    ppath = run / "06_statistics" / "switch_protocol.csv"
    c = pd.read_csv(cpath)
    proto = pd.read_csv(ppath)
    pmap = dict(zip(proto.pair.astype(str), proto.intervention.astype(str)))
    recs = []
    for r in c.to_dict("records"):
        pu = r.get("p_unadj")
        try:
            pu = float(pu)
            if not np.isfinite(pu):
                pu = np.nan
        except (TypeError, ValueError):
            pu = np.nan
        recs.append({
            **r, "p_unadj": pu,
            "protocol": pmap.get(str(r["pair"]), r.get("protocol") or ""),
            "na_reason": r.get("na_reason") or ("undefined p; excluded from family size" if not np.isfinite(pu) else ""),
        })
    recs = apply_holm_by_protocol(recs)
    cols = ["pair", "metric", "n_switch", "n_sham", "diff_mean", "lo", "hi", "p_unadj",
            "protocol", "holm_family", "family_n", "p_holm", "status", "holm_status",
            "sham_rule", "na_reason", "ci_note"]
    df = pd.DataFrame(recs)
    keep = [c for c in cols if c in df.columns] + [c for c in df.columns if c not in cols]
    df[keep].to_csv(cpath, index=False)


def npz_inventory(run: Path) -> None:
    from experiment.article1_g_closeout.checks import scan_path_columns
    _, _, refs = scan_path_columns(run)
    used = set()
    for r in refs:
        s = str(r).replace("\\", "/")
        if "traces/" in s:
            used.add("traces/" + s.split("traces/", 1)[1])
        elif s.startswith("traces/"):
            used.add(s)
    rows = []
    root = run / "traces"
    if not root.exists():
        pd.DataFrame(rows).to_csv(run / "11_reproducibility" / "npz_inventory.csv", index=False)
        return
    for f in root.rglob("*.npz"):
        rel = f.relative_to(run).as_posix()
        is_used = rel in used
        reason = "" if is_used else (
            "Present as source/stage material copied from 155415 or as a new dt file; "
            "not referenced by an active CSV path column. Left in the traces ZIP so the "
            "immutable input set remains complete."
        )
        rows.append({"npz": rel, "bytes": f.stat().st_size, "status": "used" if is_used else "unused_source_material",
                     "reason": reason})
    pd.DataFrame(rows).to_csv(run / "11_reproducibility" / "npz_inventory.csv", index=False)
    write_json(run / "11_reproducibility" / "npz_inventory_summary.json", {
        "n": len(rows), "n_used": int(sum(1 for r in rows if r["status"] == "used")),
        "n_unused_documented": int(sum(1 for r in rows if r["status"] == "unused_source_material")),
    })


def write_claims(run: Path, dt_verdict: dict) -> None:
    prod = dt_verdict.get("production_0.0125_vs_0.00625") or {}
    ok = bool(dt_verdict.get("production_pass"))
    text = f"""# Changes and claims (TZ 14.10.2026 19:29)

Object: muscle forces F_F(t) and F_E(t) only. No spikes, limb, hysteresis, or new biological mechanism.

## Changed without new simulations

- F05 sham join: endpoint (J_F,J_E), both σ, protocol type, metric from switch_protocol.csv (not startswith sham_).
- figF05_plot_data.csv / figF05_plot_manifest.json of the drawn series; main F05 is cycle_index 0–11 with n_runs.
- F02 confirmed black segments broken before 38 and after 41; 38–41 are unconnected orange points; dt_confirmed and line_segment_id in plot data.
- F04 restacked; grey window is inclusive 0–400 ms (401 samples at 1 ms); same exemplar rule.
- S01 short IDs plus decode; continuous vs class-share statuses; actual σ on factorial/fixed-σ cells.
- Holm recalculated separately inside relative_noise and current_only_fixed_sigma; undefined p is N/A, not p=1.
- Active cycles_path cleared; cycles recovered from NPZ (`recover_cycles.py`).
- External release_manifest.json; inner package_parts.json is a part list without its own SHA.
- verify_release / rebuild_analysis run from the unpacked folder via PYTHONPATH=02_code and ARTICLE1_RUN.

## New simulations

- Static dt at (42,42), σ=(1.8,1.8), n={dt_verdict.get("n_per_dt")}, 0.0125 vs 0.00625 ms""" + (
        ", then 0.00625 vs 0.003125 ms because the production pair did not pass TOL."
        if not ok and dt_verdict.get("finer_0.00625_vs_0.003125") else
        "."
    ) + f"""

## Scientific claims that stay

- Map: 232 cells, 7520 runs; only (0,0) modal inactive; 21 modal unilateral.
- (36,36) vs (42,42) at production relative noise: frequency, C and peak-error medians as in map_cells.csv.
- (38–41) are not a confirmed numerical boundary.
- Relative-noise switches change current and σ together.
- Factorial 2×2: effects are differences of means with unadjusted descriptive 95% CI; shared (120,120) σ=(6,6) baseline.

## Claims limited by numerical uncertainty

- Fixed-σ 36↔42 early_C vs sham: Holm p-values are reported inside the two-member current_only_fixed_sigma family. The 95% CIs of the mean difference remain descriptive (not Holm-adjusted CIs).
- Production-step dt at (42,42) σ=(1.8,1.8): overall={prod.get("overall")}, continuous={prod.get("continuous_status")}, class_share={prod.get("class_share_status")}.
- current-only numerically confirmed at production dt: {ok}.
{dt_verdict.get("note_if_fail") or ""}
- (36,36) relative dt is reused only because relative σ at |I|=36 equals (1.8,1.8) with the same dt scaling (see dt_fixsig42.json).
- Do not return an exact bifurcation, a settle time, or a causal “only current” claim for relative_noise protocols.

F05 cycle-0 sham C regression (unchanged source bands): boundary_fwd sham_42_42 ≈ 0.23737; fixsig_fwd fixsig_sham_42 ≈ 0.21228; onset_fwd sham_20_20 ≈ 0.16563; sym_asym_ef_fwd sham_50_190 ≈ 0.22672. Value 0.26800 from sham_120_120 must not appear as sham on these panels.

Code version: {CODE_VERSION}.
"""
    (run / "10_manuscript" / "changes_and_claims.md").write_text(text, encoding="utf-8")
    (run / "12_qa" / "changes_and_claims.md").write_text(text, encoding="utf-8")


def main() -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=N_JOBS_MAP)
    p.add_argument("--from-step", type=int, default=0)
    args = p.parse_args()
    if args.run_dir:
        run = Path(args.run_dir)
        set_current_run(run)
    else:
        run = s00_setup.main()
    set_current_run(run)
    (run / "01_frozen_plan" / "deviations_log.md").write_text(DEVIATIONS, encoding="utf-8")

    if args.from_step <= 1:
        append_log(run, "fix: copy 155415 tables")
        copy_tables(SRC_RUN, run)
        (run / "01_frozen_plan" / "deviations_log.md").write_text(DEVIATIONS, encoding="utf-8")
        from experiment.article1_g_closeout.common import SRC_ZIP_SHA, SRC_ZIPS, sha256_file
        audit = {"src_run": str(SRC_RUN), "src_zips": {}, "untouched": True, "note": "155415 ZIPs are immutable inputs"}
        for z in SRC_ZIPS:
            rec = {"exists": z.exists(), "bytes": z.stat().st_size if z.exists() else None,
                   "sha256": sha256_file(z) if z.exists() else None,
                   "expected": SRC_ZIP_SHA.get(z.name),
                   "match": (sha256_file(z) == SRC_ZIP_SHA.get(z.name)) if z.exists() else False}
            audit["src_zips"][z.name] = rec
        write_json(run / "00_input_audit" / "source_archives.json", audit)
        n = _link_tree(SRC_RUN / "traces", run / "traces")
        append_log(run, f"fix: linked traces {n}")
        blank_cycles_path(run)
        (run / "11_reproducibility" / "recover_cycles.md").write_text(
            "Cycle JSON files are not used. `cycles_path` is empty. Rebuild cycles from the `trace` NPZ "
            "with `python -m experiment.article1_g_closeout.recover_cycles --run-dir .` "
            "(see recover_cycles.py: flex-peak cycles with peak in (t_sw+400, t_end-400)).\n",
            encoding="utf-8",
        )

    if args.from_step <= 2:
        append_log(run, "fix: Holm by protocol")
        recalc_holm(run)

    if args.from_step <= 3:
        append_log(run, "fix: dt (42,42) σ=1.8 n=200")
        dt_verdict = s03b_fixsig_dt.main(args.n_jobs)
    else:
        jp = run / "04_numerics" / "dt_fixsig42.json"
        dt_verdict = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}

    if args.from_step <= 4:
        append_log(run, "fix: figures")
        s06_figures.main()
        s07_manuscript.main()
        write_claims(run, dt_verdict)

    if args.from_step <= 5:
        npz_inventory(run)
        qa_negative.main()
        # pre-pack verify: no external zips/rebuild yet
        s08_verify.main(require_rebuild=False, require_manifest=False)

    if args.from_step <= 6:
        append_log(run, "fix: rebuild_analysis")
        rebuild_analysis.run_rebuild(run, skip_figures=True)

    if args.from_step <= 7:
        s09_package.main(run)
        man = run.parent / f"{run.name}_release_manifest.json"
        s08_verify.main(manifest_path=man, require_rebuild=True, require_manifest=True)
        # copy reports into tables tree already inside run; re-zip tables only would miss late QA.
        # Re-pack tables zip so verification_report after final tests is inside.
        s09_package.main(run)

    append_log(run, "fix finished")
    print(run)
    return run


if __name__ == "__main__":
    main()
