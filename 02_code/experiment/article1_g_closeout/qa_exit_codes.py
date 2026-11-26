"""Three required negative subprocess tests: missing module, flipped class, bad SHA-256."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from experiment.article1_g_closeout.common import write_json
from experiment.article1_g_closeout.s00_setup import current_run
from experiment.article1_g_closeout.s09_package import _link_tree


def _clone(src: Path, dst: Path) -> Path:
    """Copy tables/code; hardlink traces only so mutations cannot rewrite the original run."""
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.name in ("__pycache__",):
            continue
        dest = dst / item.name
        if item.is_dir() and item.name == "traces":
            dest.mkdir(parents=True, exist_ok=True)
            _link_tree(item, dest)
        elif item.is_dir():
            shutil.copytree(item, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(item, dest)
    return dst


def _verify(run: Path, manifest: Path | None, py: str, log: list[str]) -> int:
    env = os.environ.copy()
    env["PYTHONPATH"] = str((run / "02_code").resolve())
    env["ARTICLE1_RUN"] = str(run.resolve())
    cmd = [py, "-m", "experiment.article1_g_closeout.verify_release", "--run-dir", str(run)]
    if manifest is not None:
        cmd += ["--manifest", str(manifest)]
    log.append("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(run), env=env, capture_output=True, text=True)
    log.append(proc.stdout[-4000:] if proc.stdout else "")
    log.append(proc.stderr[-2000:] if proc.stderr else "")
    log.append(f"exit {proc.returncode}")
    return int(proc.returncode)


def main(run: Path | None = None, manifest: Path | None = None) -> dict:
    run = Path(run) if run else current_run()
    py = sys.executable
    man = Path(manifest) if manifest else run.parent / f"{run.name}_release_manifest.json"
    root = Path(tempfile.mkdtemp(prefix="qa_exit_"))
    log: list[str] = ["# Negative subprocess tests (must be NOT_READY and non-zero)", ""]
    cases = []

    # 1. delete required module
    t1 = _clone(run, root / "missing_module")
    phase = t1 / "02_code" / "experiment" / "article1_g" / "phase.py"
    if phase.exists():
        phase.unlink()
    rc1 = _verify(t1, man if man.exists() else None, py, log)
    cases.append({"case": "delete_required_module", "exit": rc1, "ok": rc1 != 0})

    # 2. flip one class label
    t2 = _clone(run, root / "flip_class")
    mp = t2 / "05_processed" / "map_runs.csv"
    df = pd.read_csv(mp, low_memory=False)
    old = str(df.loc[df.index[0], "atlas_type"])
    df.loc[df.index[0], "atlas_type"] = "inactive" if old != "inactive" else "unilateral"
    df.to_csv(mp, index=False)
    rc2 = _verify(t2, man if man.exists() else None, py, log)
    cases.append({"case": "flip_class_label", "exit": rc2, "ok": rc2 != 0, "from": old})

    # 3. corrupt checksum in a copy of the external manifest
    t3 = _clone(run, root / "bad_sha")
    man_bad = root / "bad_sha_manifest.json"
    if man.exists():
        data = json.loads(man.read_text(encoding="utf-8"))
        if data.get("parts"):
            data["parts"][0]["sha256"] = "0" * 64
        man_bad.write_text(json.dumps(data, indent=2), encoding="utf-8")
    else:
        man_bad.write_text(json.dumps({
            "run_id": t3.name, "code_version": "x",
            "parts": [{"file": "missing.zip", "bytes": 1, "sha256": "0" * 64, "n_members": 0}],
        }), encoding="utf-8")
    rc3 = _verify(t3, man_bad, py, log)
    cases.append({"case": "corrupt_checksum", "exit": rc3, "ok": rc3 != 0})

    all_ok = all(c["ok"] for c in cases)
    out = {
        "all_nonzero_as_required": all_ok,
        "cases": cases,
        "log": "\n".join(log),
        "note": "Temporary clones only; original run is unchanged.",
    }
    write_json(run / "12_qa" / "qa_exit_codes.json", {k: v for k, v in out.items() if k != "log"})
    (run / "12_qa" / "qa_exit_codes.md").write_text("\n".join(log), encoding="utf-8")
    shutil.rmtree(root, ignore_errors=True)
    return out


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "log"}, indent=2))
    sys.exit(0 if r.get("all_nonzero_as_required") else 1)
