"""TZ 16.10.2026 15:32: final article-1 release. Do not overwrite 200254 source ZIPs."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_closeout import (
    qa_exit_codes, qa_negative, rebuild_analysis, s00_setup, s06_figures, s07_manuscript,
    s08_verify, s09_package, s13_reconcile, verify_clean,
)
from experiment.article1_g_closeout.common import (
    CODE_VERSION, N_JOBS_MAP, PKG, SRC_RUN, SRC_ZIPS, append_log, write_json,
)
from experiment.article1_g_closeout.run_fix import copy_tables, relativize_all_csv_paths
from experiment.article1_g_closeout.s00_setup import set_current_run
from experiment.article1_g_closeout.s09_package import _link_tree, copy_code
from experiment.article1_muscle.common import environment

DEVIATIONS = """# Deviations from analysis_plan_frozen.md

The frozen plan file is unchanged. This log records the 16.10.2026 15:32 final release.

1. **Source archives.** Immutable inputs are the four `20261015_200254_*` ZIPs plus their external manifest. NPZ arrays are not rewritten.

2. **Map classification.** Features and classes were re-extracted from all 7520 saved map trajectories with `experiment.article1_g_final.classify.atlas_type` (frozen 13.10.2026 18:24) via `score_static_rec`. `window_dfreq_hz` is persisted. Each previous discrepancy is in `class_reconciliation.csv`. Missing `window_dfreq_hz` in the old table is a table error, not a reason to NA-mask the frozen window_drift rule. Thresholds were not retuned.

3. **Clean folder.** `experiment.article1_g` (including `phase.py`) is shipped. `verify_release` exits non-zero on NOT_READY, import error, missing file, class mismatch, or bad SHA-256. Three negative subprocess tests are required.

4. **Claims.** F02 seven-point statuses stay table-driven: 34,35,44,45 pass; 37,43,46 fail on class shares; 38–41 are not a confirmed boundary. Fixed-σ wording remains “observed early transient response”; claim_allowed=false. 7520 trajectories in 232 measured points; seeds reused across some conditions. Operational class is not a bifurcation.

No spikes, limb, hysteresis, new metrics, new parameter regions, or new hypotheses were added.
"""


def archive_old_reports() -> Path:
    dest = PKG / "archive_20261015_200254"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "ARCHIVAL.txt").write_text(
        "Archival copies of the 20261015_200254 verification reports. "
        "Not the final 16.10.2026 release.\n", encoding="utf-8")
    for name in (
        "20261015_200254_b6e22e42d245_verification_report.json",
        "20261015_200254_b6e22e42d245_verification_report.md",
        "20261015_200254_b6e22e42d245_clean_verification_report.json",
        "20261015_200254_b6e22e42d245_clean_verification_report.md",
    ):
        src = PKG / name
        if src.exists() and not (dest / name).exists():
            shutil.copy2(src, dest / name)
            src.write_text("# ARCHIVAL\n\nSuperseded by the 16.10.2026 final release. "
                           f"Copy: archive_20261015_200254/{name}\n", encoding="utf-8")
    return dest


def write_claims(run: Path) -> None:
    gate = {}
    gp = run / "04_numerics" / "claim_gate.json"
    if gp.exists():
        gate = json.loads(gp.read_text(encoding="utf-8"))
    qa = {}
    qp = run / "06_statistics" / "map_qa.json"
    if qp.exists():
        qa = json.loads(qp.read_text(encoding="utf-8"))
    dtj = {}
    dp = run / "06_statistics" / "dt_choice.json"
    if dp.exists():
        dtj = json.loads(dp.read_text(encoding="utf-8"))
    st = run / "04_numerics" / "dt_f02_status.csv"
    f02 = ""
    if st.exists():
        import pandas as pd
        d = pd.read_csv(st)
        lines = [
            f"- J=({r.i_flex:g},{r.i_ext:g}) overall={r.overall} cont={r.continuous_status} "
            f"class={r.class_share_status} n={r.n_coarse}/{r.n_fine}"
            for r in d.itertuples()
        ]
        f02 = "\n".join(lines)
    text = f"""# Changes and claims (TZ 16.10.2026 15:32)

Object: muscle forces F_F(t) and F_E(t) only. No spikes, limb, hysteresis, or biological mechanism.
Classifier: experiment.article1_g_final.classify.atlas_type, frozen 13.10.2026 18:24.

## Map classification

{qa.get('n_runs')} trajectories in {qa.get('n_cells')} measured points; seeds are reused across some conditions.
Label discrepancies resolved: {qa.get('n_label_disagree')} (unresolved={qa.get('n_unresolved')}).
Modal inactive={qa.get('n_modal_inactive')}; modal unilateral={qa.get('n_modal_unilateral')}.
Operational class is not a bifurcation and not a proven biological mechanism.

## F02 dt (table join, not a heuristic)

Production pair 0.0125 vs 0.00625 ms, relative noise, n=200, seeds 240000+. TOL unchanged.
{f02 or "- dt_f02_status.csv not yet written"}

{dtj.get('f02_note', '')}
38–41 remain unconfirmed and are not a confirmed boundary.

## Factorial 2×2

Primary: independent-sample mean differences, unadjusted descriptive 95% CI (factorial_effects_frozen.csv).
Class shares from the factorial cells are not used in the article.

## Fixed-σ 36↔42

claim_allowed={gate.get('claim_allowed', False)}. current_only_numerically_confirmed={gate.get('current_only_numerically_confirmed', False)}.
Allowed wording: observed early transient response at fixed σ=(1.8,1.8).
Forbidden: numerically proven current-only effect at the production step.

Code version: {CODE_VERSION}.
"""
    (run / "10_manuscript" / "changes_and_claims.md").write_text(text, encoding="utf-8")
    (run / "12_qa" / "changes_and_claims.md").write_text(text, encoding="utf-8")


def log_versions(run: Path) -> None:
    env = environment(run)
    lines = [
        "# Command and library log",
        f"utc: {datetime.now(timezone.utc).isoformat()}",
        f"python: {sys.executable} {sys.version.replace(chr(10), ' ')}",
        f"code_version: {CODE_VERSION}",
        json.dumps(env, indent=2, default=str),
    ]
    (run / "11_reproducibility" / "command_library_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def traces_src() -> Path:
    p = SRC_RUN / "traces"
    if p.exists() and any(p.rglob("*.npz")):
        return p
    alt = PKG / f"_clean_verify_{SRC_RUN.name}" / SRC_RUN.name / "traces"
    if alt.exists() and any(alt.rglob("*.npz")):
        return alt
    import zipfile
    for z in SRC_ZIPS:
        if "traces_" not in z.name:
            continue
        print(f"g16: extracting {z.name} into {PKG} (NPZ arrays unchanged)", flush=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(PKG)
    p = SRC_RUN / "traces"
    if p.exists() and any(p.rglob("*.npz")):
        return p
    raise FileNotFoundError("map/switch traces not found after extracting 200254 trace ZIPs")


def main() -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=N_JOBS_MAP)
    p.add_argument("--from-step", type=int, default=0)
    args = p.parse_args()
    archive_old_reports()
    if args.run_dir:
        run = Path(args.run_dir)
        set_current_run(run)
        os.environ["ARTICLE1_RUN"] = str(run)
    else:
        run = s00_setup.main()
    set_current_run(run)
    os.environ["ARTICLE1_RUN"] = str(run)
    os.environ["ARTICLE1_N_JOBS"] = str(args.n_jobs)
    (run / "01_frozen_plan" / "deviations_log.md").write_text(DEVIATIONS, encoding="utf-8")
    log_versions(run)

    if args.from_step <= 0:
        append_log(run, "g16: copy 200254 tables (not 02_code as final, not traces)")
        copy_tables(SRC_RUN, run)
        for stale in (
            run / "12_qa" / "rebuild_diff.csv",
            run / "12_qa" / "rebuild_summary.json",
            run / "12_qa" / "rebuild_tol.json",
            run / "12_qa" / "verification_report.json",
            run / "12_qa" / "verification_report.md",
            run / "02_code",
        ):
            if stale.is_dir():
                shutil.rmtree(stale)
            elif stale.exists():
                stale.unlink()
        (run / "01_frozen_plan" / "deviations_log.md").write_text(DEVIATIONS, encoding="utf-8")
        n = _link_tree(traces_src(), run / "traces")
        append_log(run, f"g16: linked traces {n}")
        relativize_all_csv_paths(run)
        copy_code(run)
        log_versions(run)

    if args.from_step <= 1:
        append_log(run, "g16: reconcile 7520 map NPZ with frozen classifier")
        s13_reconcile.main(args.n_jobs)

    if args.from_step <= 2:
        append_log(run, "g16: figures + manuscript + claims")
        s06_figures.main()
        s07_manuscript.main()
        write_claims(run)

    if args.from_step <= 3:
        append_log(run, "g16: freeze tols then rebuild from NPZ")
        rebuild_analysis.freeze_tol(run)
        rebuild_analysis.run_rebuild(run, skip_figures=True)
        relativize_all_csv_paths(run)

    if args.from_step <= 4:
        append_log(run, "g16: in-process negative tests + prepackage verify")
        qa_negative.main()
        s08_verify.main(require_rebuild=True, require_manifest=False)
        pre = run / "12_qa" / "verification_report.json"
        if pre.exists():
            data = json.loads(pre.read_text(encoding="utf-8"))
            data["role"] = "prepackage_only"
            (run / "12_qa" / "verification_report_prepackage_only.json").write_text(
                json.dumps(data, indent=2), encoding="utf-8")
            pre.unlink()
        md = run / "12_qa" / "verification_report.md"
        if md.exists():
            shutil.move(str(md), str(run / "12_qa" / "verification_report_prepackage_only.md"))

    if args.from_step <= 5:
        append_log(run, "g16: pack + external manifest")
        s09_package.main(run)
        man = run.parent / f"{run.name}_release_manifest.json"
        report = s08_verify.main(manifest_path=man, require_rebuild=True, require_manifest=True)
        shutil.copy2(run / "12_qa" / "verification_report.json",
                     run.parent / f"{run.name}_verification_report.json")
        shutil.copy2(run / "12_qa" / "verification_report.md",
                     run.parent / f"{run.name}_verification_report.md")
        inner_j = run / "12_qa" / "verification_report.json"
        inner_m = run / "12_qa" / "verification_report.md"
        if inner_j.exists():
            inner_j.unlink()
        if inner_m.exists():
            inner_m.unlink()
        append_log(run, f"g16: author-folder verify {report.get('status')} fail={report.get('n_fail')}")

        append_log(run, "g16: three negative subprocess tests")
        neg = qa_exit_codes.main(run, man)
        append_log(run, f"g16: qa_exit_codes ok={neg.get('all_nonzero_as_required')}")
        if not neg.get("all_nonzero_as_required"):
            raise RuntimeError(f"negative exit-code tests failed: {neg.get('cases')}")

        append_log(run, "g16: clean-folder from ZIPs + manifest only")
        clean = verify_clean.main(kit_dir=PKG, work_dir=PKG / f"_clean_verify_{run.name}",
                                  bootstrap_python=sys.executable, manifest=man)
        if (PKG / f"_clean_verify_{run.name}" / "clean_folder_commands.md").exists():
            shutil.copy2(PKG / f"_clean_verify_{run.name}" / "clean_folder_commands.md",
                         run / "11_reproducibility" / "clean_folder_commands.md")
        inner = Path(clean.get("run") or "")
        if inner and (inner / "12_qa" / "verification_report.json").exists():
            shutil.copy2(inner / "12_qa" / "verification_report.json",
                         run.parent / f"{run.name}_clean_verification_report.json")
            shutil.copy2(inner / "12_qa" / "verification_report.md",
                         run.parent / f"{run.name}_clean_verification_report.md")
        append_log(run, f"g16: clean verify {clean.get('status')} exit={clean.get('exit')}")
        if int(clean.get("exit", 1)) != 0:
            raise RuntimeError(f"clean-folder verify failed: {clean}")
        set_current_run(run)
        os.environ["ARTICLE1_RUN"] = str(run)

    append_log(run, "g16 finished")
    print(run)
    return run


if __name__ == "__main__":
    main()
