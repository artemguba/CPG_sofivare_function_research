"""Clean-folder reproduction from transferred ZIPs + external manifest only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], cwd: Path, env: dict, log: list[str]) -> int:
    log.append(f"$ {' '.join(cmd)}")
    log.append(f"cwd={cwd}")
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    if proc.stdout:
        log.append(proc.stdout[-12000:])
    if proc.stderr:
        log.append(proc.stderr[-8000:])
    log.append(f"exit {proc.returncode}")
    log.append("")
    return int(proc.returncode)


def main(kit_dir: Path | None = None, work_dir: Path | None = None,
         bootstrap_python: str | None = None, manifest: Path | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--kit-dir", required=kit_dir is None)
    p.add_argument("--work-dir", required=work_dir is None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--python", default=None, help="bootstrap interpreter used only to create the venv")
    args = p.parse_args([]) if kit_dir is not None else p.parse_args()
    kit = Path(kit_dir or args.kit_dir).resolve()
    work = Path(work_dir or args.work_dir).resolve()
    py0 = bootstrap_python or args.python or sys.executable
    log: list[str] = [
        "# Clean-folder verification log",
        f"utc: {datetime.now(timezone.utc).isoformat()}",
        f"kit: {kit}",
        f"work: {work}",
        f"bootstrap_python: {py0}",
        "rule: no author project PYTHONPATH, no author .venv, no SRC_RUN, no CURRENT_RUN.txt",
        "",
    ]
    man_src = Path(manifest or args.manifest).resolve() if (manifest or getattr(args, "manifest", None)) else None
    if man_src is None:
        mans = sorted(kit.glob("*_release_manifest.json"), key=lambda x: x.stat().st_mtime, reverse=True)
        if not mans:
            raise FileNotFoundError(f"no release_manifest.json in {kit}")
        man_src = mans[0]
    man = json.loads(man_src.read_text(encoding="utf-8"))
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    def _place(src: Path, dst: Path) -> None:
        if dst.exists():
            dst.unlink()
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    _place(man_src, work / man_src.name)
    for part in man["parts"]:
        src = kit / part["file"]
        if not src.exists():
            raise FileNotFoundError(src)
        _place(src, work / part["file"])

    # 1. hash check
    hash_ok = True
    for part in man["parts"]:
        zp = work / part["file"]
        got = _sha256(zp)
        size = zp.stat().st_size
        rec = {"file": part["file"], "expected_sha": part["sha256"], "got_sha": got,
               "expected_bytes": part["bytes"], "got_bytes": size}
        log.append(json.dumps(rec))
        if got != part["sha256"] or size != int(part["bytes"]):
            hash_ok = False
    log.append(f"hash_check {'PASS' if hash_ok else 'FAIL'}")
    if not hash_ok:
        (work / "clean_folder_commands.md").write_text("\n".join(log), encoding="utf-8")
        return {"status": "NOT_READY", "n_fail": 1, "log": str(work / "clean_folder_commands.md")}

    # 2. unpack
    for part in man["parts"]:
        zp = work / part["file"]
        log.append(f"$ unzip {zp.name}")
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(work)
            log.append(f"members={len(zf.infolist())}")
    inner = work / man["run_id"]
    if not inner.exists():
        cands = [d for d in work.iterdir() if d.is_dir() and (d / "05_processed").exists()]
        inner = cands[0] if cands else work
    log.append(f"unpacked_run={inner}")

    # 3. venv + deps
    venv = work / ".venv_verify"
    rc = _run([py0, "-m", "venv", str(venv)], work, os.environ.copy(), log)
    vpy = venv / "Scripts" / "python.exe"
    if not vpy.exists():
        vpy = venv / "bin" / "python"
    env = os.environ.copy()
    env["PYTHONPATH"] = str((inner / "02_code").resolve())
    env["ARTICLE1_RUN"] = str(inner.resolve())
    env["PATH"] = str((venv / "Scripts").resolve()) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(venv)
    for k in ("CURRENT_RUN",):
        env.pop(k, None)
    req = inner / "11_reproducibility" / "requirements.txt"
    rc = _run([str(vpy), "-m", "pip", "install", "--upgrade", "pip"], work, env, log) or rc
    rc = _run([str(vpy), "-m", "pip", "install", "-r", str(req)], work, env, log) or rc

    # 4–6. recompute, compare, figures
    rc = _run([str(vpy), "-m", "experiment.article1_g_closeout.rebuild_analysis",
               "--run-dir", str(inner), "--skip-figures"], inner, env, log) or rc
    rc = _run([str(vpy), "-m", "experiment.article1_g_closeout.s06_figures"], inner, env, log) or rc
    man_path = work / man_src.name
    rc_v = _run([str(vpy), "-m", "experiment.article1_g_closeout.verify_release",
                 "--run-dir", str(inner), "--manifest", str(man_path)], inner, env, log)
    rc = rc_v or rc
    log_path = inner / "11_reproducibility" / "clean_folder_commands.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(log), encoding="utf-8")
    (work / "clean_folder_commands.md").write_text("\n".join(log), encoding="utf-8")
    status = "READY_FOR_MANUSCRIPT" if rc_v == 0 else "NOT_READY"
    out = {"status": status, "exit": rc_v, "pipeline_exit": rc, "run": str(inner), "log": str(log_path)}
    (work / "clean_verify_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    report = main()
    sys.exit(0 if report.get("exit", 1) == 0 else 1)
