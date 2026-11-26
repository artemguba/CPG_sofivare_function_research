"""Run from a clean extracted package directory: no SRC_RUN, no external CURRENT_RUN.txt."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from experiment.article1_g_closeout.s00_setup import set_current_run
from experiment.article1_g_closeout import s08_verify


def main() -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--manifest", default=None, help="external release_manifest.json")
    args = p.parse_args()
    run = Path(args.run_dir).resolve()
    if not (run / "05_processed").exists():
        subs = [d for d in run.iterdir() if d.is_dir() and (d / "05_processed").exists()]
        if subs:
            run = subs[0]
    os.environ["ARTICLE1_RUN"] = str(run)
    set_current_run(run)
    man = Path(args.manifest).resolve() if args.manifest else None
    if man is None:
        sib = run.parent / f"{run.name}_release_manifest.json"
        if sib.exists():
            man = sib
        else:
            loc = run / ".." 
    report = s08_verify.main(manifest_path=man, require_rebuild=True, require_manifest=True)
    print(run / "12_qa" / "verification_report.md")
    return report


if __name__ == "__main__":
    import sys
    try:
        report = main()
    except Exception as exc:
        print(f"VERIFY_ERROR {type(exc).__name__}: {exc}", flush=True)
        sys.exit(2)
    ok = report.get("status") == "READY_FOR_MANUSCRIPT" and int(report.get("n_fail", 1)) == 0
    sys.exit(0 if ok else 1)
