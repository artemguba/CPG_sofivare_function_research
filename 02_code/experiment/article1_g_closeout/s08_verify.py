"""qa/verification_report.json — READY only if every required test PASSes from an actual condition."""
from __future__ import annotations

from pathlib import Path

from experiment.article1_g_closeout.checks import run_all_tests
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_final.common import append_log, write_json


def main(manifest_path: Path | None = None, require_rebuild: bool = True,
         require_manifest: bool = True) -> dict:
    run = current_run()
    report = run_all_tests(run, manifest_path=manifest_path,
                           require_rebuild=require_rebuild, require_manifest=require_manifest)
    write_json(run / "12_qa" / "verification_report.json", report)
    lines = [f"# Verification {report['status']}", "",
             f"tests={report['n_tests']} fail={report['n_fail']} code={report.get('code_version','')}", ""]
    for t in report["tests"]:
        lines.append(f"- **{t['status']}** `{t['test']}` expected={t['expected']} actual={t['actual']} ({t['source']})")
        if t.get("problem_keys"):
            lines.append(f"  keys: {t['problem_keys'][:8]}")
    (run / "12_qa" / "verification_report.md").write_text("\n".join(lines), encoding="utf-8")
    append_log(run, f"s08: {report['status']} fail={report['n_fail']}")
    return report


if __name__ == "__main__":
    import sys
    report = main()
    sys.exit(0 if report.get("status") == "READY_FOR_MANUSCRIPT" and report.get("n_fail", 1) == 0 else 1)
