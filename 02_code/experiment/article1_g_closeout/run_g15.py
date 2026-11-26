"""TZ 15.10.2026 19:41: new run_id from 194611. Do not overwrite source ZIPs."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_closeout import (
    inventory, qa_negative, rebuild_analysis, s00_setup, s06_figures, s07_manuscript,
    s08_verify, s09_package, s10_f02_dt, s11_factorial_audit, s12_claim_gate,
)
from experiment.article1_g_closeout.common import (
    CODE_VERSION, N_JOBS_MAP, PKG, SRC_RUN, SRC_ZIP_SHA, SRC_ZIPS, append_log, sha256_file, write_json,
)
from experiment.article1_g_closeout.run_fix import copy_tables, relativize_all_csv_paths
from experiment.article1_g_closeout.s00_setup import set_current_run
from experiment.article1_g_closeout.s09_package import _link_tree, copy_code
from experiment.article1_muscle.common import environment

DEVIATIONS = """# Deviations from analysis_plan_frozen.md

The frozen plan file is unchanged. This log records the 15.10.2026 19:41 verification layer.

1. **Source archives.** Immutable inputs are the three `20261014_194611_*` ZIPs. They are not overwritten. New results live under a new run_id.

2. **F02 dt labels.** The plan already required a production-pair CI check. This TZ adds n=200 relative-noise 0.0125 vs 0.00625 ms jobs for J=34,35,37,43,44,45,46 (seeds 240000+, written before launch). F02 is joined to dt_f02_status.csv and dt_choice.csv. The heuristic “everything except 38–41 is confirmed” is withdrawn. A finer-dt pair is not used to back-confirm a failed production pair. TOL is unchanged.

3. **Factorial primary estimator.** Unchanged: independent-sample difference of means ± 1.96 SE, unadjusted descriptive 95% CI. Seed-blocked paired contrasts are an additional table only if the instrumental RNG coupling test passes. The primary method is not switched according to which interval looks more favourable.

4. **Fixed-σ 36↔42.** No new strong-claim simulations. claim_allowed=false; current_only_numerically_confirmed=false. validation_plan.json records what a prospective confirmation would require.

5. **Inventory.** npz_inventory.csv is not evidence of NPZ use. Unreferenced switch traces are unused_source_material. Source-ZIP byte duplicates of traces/fixsig are documented.

No spikes, limb, hysteresis, exact bifurcation, or new biological mechanism claims were added.
"""


def write_claims(run: Path) -> None:
    gate = {}
    gp = run / "04_numerics" / "claim_gate.json"
    if gp.exists():
        gate = json.loads(gp.read_text(encoding="utf-8"))
    st = run / "04_numerics" / "dt_f02_status.csv"
    f02 = ""
    if st.exists():
        import pandas as pd
        d = pd.read_csv(st)
        lines = [f"- J=({r.i_flex:g},{r.i_ext:g}) overall={r.overall} cont={r.continuous_status} class={r.class_share_status} n={r.n_coarse}/{r.n_fine}"
                 for r in d.itertuples()]
        f02 = "\n".join(lines)
    text = f"""# Changes and claims (TZ 15.10.2026 19:41)

Object: muscle forces F_F(t) and F_E(t) only. No spikes, limb, hysteresis, or biological mechanism.

## F02 dt (table join, not a heuristic)

Production pair 0.0125 vs 0.00625 ms, relative noise, n=200, new seeds 240000+. TOL unchanged.
{f02 or "- dt_f02_status.csv not yet written"}

Allowed wording: a diagonal point is dt-confirmed only if that table row is overall PASS. 38–41 remain failed. Unchecked J are not PASS. The confirmed line joins only neighbouring PASS points.

Supporting tables: dt_f02_status.csv, dt_f02_metric_ci.csv, figF02_diag.csv.

## Factorial 2×2

Primary: independent-sample mean differences, unadjusted descriptive 95% CI (factorial_effects_frozen.csv). Not median differences. Not a significance family.
Seed-blocked table is secondary if seed_coupling_test.json reports coupled_base_stream=true.
Shared (120,120) σ=(6,6) is one sample of 100 (byte hashes), not 200 independent runs.

## Fixed-σ 36↔42

claim_allowed={gate.get("claim_allowed", False)}. current_only_numerically_confirmed={gate.get("current_only_numerically_confirmed", False)}.
Allowed wording: observed early contrast at fixed σ=(1.8,1.8). Forbidden: numerically confirmed current-only effect at the production step.
Tables: dt_fixsig_validation.csv, switch_dt_effects.csv, claim_gate.json, validation_plan.json.

## Map / F05 / Holm

Unchanged scientific numbers of 194611 except F02 labels and documented inventory. F05 sham join and Holm families stay as in 194611.

Code version: {CODE_VERSION}.
"""
    (run / "10_manuscript" / "changes_and_claims.md").write_text(text, encoding="utf-8")
    (run / "12_qa" / "changes_and_claims.md").write_text(text, encoding="utf-8")


def log_versions(run: Path) -> None:
    env = environment(run)
    lines = [
        f"# Command and library log",
        f"utc: {datetime.now(timezone.utc).isoformat()}",
        f"python: {sys.executable} {sys.version.replace(chr(10), ' ')}",
        f"code_version: {CODE_VERSION}",
        json.dumps(env, indent=2, default=str),
    ]
    (run / "11_reproducibility" / "command_library_log.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def unpack_clean(run: Path, man_path: Path) -> Path:
    dest = PKG / f"_clean_verify_{run.name}"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    man = json.loads(man_path.read_text(encoding="utf-8"))
    for part in man["parts"]:
        zp = man_path.parent / part["file"]
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(dest)
    inner = dest / run.name
    if not inner.exists():
        inner = dest
    return inner


def main() -> Path:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=N_JOBS_MAP)
    p.add_argument("--from-step", type=int, default=0)
    args = p.parse_args()
    if args.run_dir:
        run = Path(args.run_dir)
        set_current_run(run)
        os.environ["ARTICLE1_RUN"] = str(run)
    else:
        run = s00_setup.main()
    set_current_run(run)
    os.environ["ARTICLE1_RUN"] = str(run)
    (run / "01_frozen_plan" / "deviations_log.md").write_text(DEVIATIONS, encoding="utf-8")
    log_versions(run)

    if args.from_step <= 0:
        append_log(run, "g15: copy 194611 tables (not 02_code, not traces)")
        # copy_tables copies all non-trace dirs; drop stale QA that must not confer PASS
        copy_tables(SRC_RUN, run)
        for stale in (
            run / "12_qa" / "rebuild_diff.csv",
            run / "12_qa" / "verification_report.json",
            run / "12_qa" / "verification_report.md",
        ):
            if stale.exists():
                stale.unlink()
        (run / "01_frozen_plan" / "deviations_log.md").write_text(DEVIATIONS, encoding="utf-8")
        n = _link_tree(SRC_RUN / "traces", run / "traces")
        append_log(run, f"g15: linked traces {n}")
        relativize_all_csv_paths(run)
        copy_code(run)
        log_versions(run)

    if args.from_step <= 1:
        append_log(run, "g15: F02 seed plan then dt jobs")
        s10_f02_dt.main(args.n_jobs)

    if args.from_step <= 2:
        append_log(run, "g15: factorial audit")
        s11_factorial_audit.main()

    if args.from_step <= 3:
        append_log(run, "g15: claim gate (no new strong-claim sims)")
        s12_claim_gate.main()

    if args.from_step <= 4:
        append_log(run, "g15: inventory")
        inventory.main(run)

    if args.from_step <= 5:
        append_log(run, "g15: figures + manuscript")
        s06_figures.main()
        s07_manuscript.main()
        write_claims(run)

    if args.from_step <= 6:
        append_log(run, "g15: freeze tols then rebuild from NPZ")
        rebuild_analysis.freeze_tol(run)
        rebuild_analysis.run_rebuild(run, skip_figures=True)
        relativize_all_csv_paths(run)

    if args.from_step <= 7:
        append_log(run, "g15: negative tests + prepackage verify")
        qa_negative.main()
        s08_verify.main(require_rebuild=True, require_manifest=False)
        pre = run / "12_qa" / "verification_report.json"
        if pre.exists():
            data = json.loads(pre.read_text(encoding="utf-8"))
            data["role"] = "prepackage_only"
            data["note"] = "Does not contain SHA-256 of the release ZIPs."
            (run / "12_qa" / "verification_report_prepackage_only.json").write_text(
                json.dumps(data, indent=2), encoding="utf-8")
            pre.unlink()
        md = run / "12_qa" / "verification_report.md"
        if md.exists():
            shutil.move(str(md), str(run / "12_qa" / "verification_report_prepackage_only.md"))

    if args.from_step <= 8:
        append_log(run, "g15: pack + external manifest")
        s09_package.main(run)
        man = run.parent / f"{run.name}_release_manifest.json"
        report = s08_verify.main(manifest_path=man, require_rebuild=True, require_manifest=True)
        shutil.copy2(run / "12_qa" / "verification_report.json",
                     run.parent / f"{run.name}_verification_report.json")
        shutil.copy2(run / "12_qa" / "verification_report.md",
                     run.parent / f"{run.name}_verification_report.md")
        # remove inner final report so the ZIP is not self-certifying; keep prepackage_only
        inner_j = run / "12_qa" / "verification_report.json"
        inner_m = run / "12_qa" / "verification_report.md"
        if inner_j.exists():
            inner_j.unlink()
        if inner_m.exists():
            inner_m.unlink()
        append_log(run, f"g15: author-folder verify {report.get('status')} fail={report.get('n_fail')}")

        append_log(run, "g15: clean-folder unpack → rebuild → verify")
        clean = unpack_clean(run, man)
        os.environ["ARTICLE1_RUN"] = str(clean)
        os.environ["PYTHONPATH"] = str(clean / "02_code")
        set_current_run(clean)
        cmd_log = run / "11_reproducibility" / "clean_folder_commands.md"
        py = sys.executable
        cmds = [
            [py, "-m", "experiment.article1_g_closeout.rebuild_analysis", "--run-dir", str(clean), "--skip-figures"],
            [py, "-m", "experiment.article1_g_closeout.verify_release", "--run-dir", str(clean),
             "--manifest", str(man)],
        ]
        lines = ["# Clean-folder verification", f"dir: {clean}", f"PYTHONPATH={clean / '02_code'}", ""]
        env = os.environ.copy()
        env["ARTICLE1_RUN"] = str(clean)
        env["PYTHONPATH"] = str(clean / "02_code")
        env.pop("CURRENT_RUN", None)
        rc = 0
        for c in cmds:
            lines.append("$ " + " ".join(c))
            proc = subprocess.run(c, cwd=str(clean), env=env, capture_output=True, text=True)
            lines.append(proc.stdout[-4000:] if proc.stdout else "")
            lines.append(proc.stderr[-2000:] if proc.stderr else "")
            lines.append(f"exit {proc.returncode}")
            rc = proc.returncode or rc
        cmd_log.write_text("\n".join(lines), encoding="utf-8")
        shutil.copy2(cmd_log, clean / "11_reproducibility" / "clean_folder_commands.md")
        if (clean / "12_qa" / "verification_report.json").exists():
            shutil.copy2(clean / "12_qa" / "verification_report.json",
                         run.parent / f"{run.name}_clean_verification_report.json")
        append_log(run, f"g15: clean verify exit={rc}")
        set_current_run(run)
        os.environ["ARTICLE1_RUN"] = str(run)

    append_log(run, "g15 finished")
    print(run)
    return run


if __name__ == "__main__":
    main()
