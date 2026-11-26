"""Re-run figures, rebuild (fixed class merge), verify, package. Final s08 with manifest is not re-zipped."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from experiment.article1_g_closeout import qa_negative, s06_figures, s07_manuscript, s08_verify, s09_package
from experiment.article1_g_closeout.rebuild_analysis import run_rebuild
from experiment.article1_g_closeout.run_fix import npz_inventory, relativize_all_csv_paths, write_claims
from experiment.article1_g_closeout.s00_setup import set_current_run


def main():
    run = Path(r"c:\Users\User\Desktop\CPG\Rybak_CPG\Дифференциальные_методы_изучения_CPG\article1_g_closeout_revision\20261014_194611_b6e22e42d245")
    set_current_run(run)
    relativize_all_csv_paths(run)
    s06_figures.main()
    s07_manuscript.main()
    jp = run / "04_numerics" / "dt_fixsig42.json"
    dt_verdict = json.loads(jp.read_text(encoding="utf-8")) if jp.exists() else {}
    write_claims(run, dt_verdict)
    npz_inventory(run)
    qa_negative.main()
    run_rebuild(run, skip_figures=True)
    s08_verify.main(require_rebuild=True, require_manifest=False)
    s09_package.main(run)
    man = run.parent / f"{run.name}_release_manifest.json"
    report = s08_verify.main(manifest_path=man, require_rebuild=True, require_manifest=True)
    shutil.copy2(run / "12_qa" / "verification_report.json",
                 run.parent / f"{run.name}_verification_report.json")
    shutil.copy2(run / "12_qa" / "verification_report.md",
                 run.parent / f"{run.name}_verification_report.md")
    print("STATUS", report.get("status"), "fail", report.get("n_fail"))
    print(run / "12_qa" / "verification_report.md")


if __name__ == "__main__":
    main()
