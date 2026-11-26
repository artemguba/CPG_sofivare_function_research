"""Code, traces, split zips, external release_manifest.json (SHA not inside the same ZIP)."""
from __future__ import annotations

import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_closeout.common import (
    CODE_VERSION, PKG, PROJECT_ROOT, SRC_RUN, append_log, sha256_file, write_json,
)
from experiment.article1_g_closeout.s00_setup import current_run

CODE_PKGS = ("article1_g_closeout", "article1_g_final", "article1_muscle", "article1_g_close",
             "article1_g_ext", "article1_map200", "article1_g")
CODE_FILES = ("fullsys.py", "network_config.py", "network_wrapper.py", "rybak2002_data.py", "__init__.py")

# Telegram / Drive style cap: each archive must stay under 2 GiB.
MAX_ARCHIVE_BYTES = 2 * 1024 * 1024 * 1024

MAP_TOP = ("traces/survey/", "traces/diag/", "traces/adapt/", "traces/branch/", "traces/dt/")


def _posix(rel: Path) -> str:
    return rel.as_posix()


def _is_switch_trace(rel: Path) -> bool:
    p = _posix(rel)
    return p.startswith("traces/switch/") or p.startswith("traces/fixsig")


def _is_map_trace(rel: Path) -> bool:
    p = _posix(rel)
    if not p.startswith("traces/"):
        return False
    if any(p.startswith(top) for top in MAP_TOP):
        return True
    return p.startswith("traces/dt_f02")


def _is_fact_trace(rel: Path) -> bool:
    p = _posix(rel)
    return p.startswith("traces/") and not _is_switch_trace(rel) and not _is_map_trace(rel)


REQUIREMENTS = """numpy==2.5.0
pandas==3.0.3
matplotlib==3.11.0
scipy==1.18.0
joblib==1.5.3
"""

REPRODUCE = """# Clean-directory verification (no author's .venv, no SRC_RUN, no CURRENT_RUN.txt)

Work only from the four transferred ZIP files and the external `release_manifest.json`.
Required order: hash check → unpack → install dependencies → recompute from NPZ → row-wise compare → dependent figures → final verify.

PowerShell (empty folder that contains only the ZIPs and the manifest):

```
python -m experiment.article1_g_closeout.verify_clean --kit-dir . --work-dir .\\_clean
```

Manual equivalent:

```
python -m venv .venv_verify
.\\.venv_verify\\Scripts\\python.exe -m pip install -r {run_id}\\11_reproducibility\\requirements.txt
$env:PYTHONPATH = (Resolve-Path .\\{run_id}\\02_code).Path
$env:ARTICLE1_RUN = (Resolve-Path .\\{run_id}).Path
.\\.venv_verify\\Scripts\\python.exe -m experiment.article1_g_closeout.rebuild_analysis --run-dir .\\{run_id} --skip-figures
.\\.venv_verify\\Scripts\\python.exe -m experiment.article1_g_closeout.s06_figures
.\\.venv_verify\\Scripts\\python.exe -m experiment.article1_g_closeout.verify_release --run-dir .\\{run_id} --manifest .\\{run_id}_release_manifest.json
```

Do not point PYTHONPATH at the original project tree or the author's .venv.
A missing module, class mismatch, wrong SHA-256, or NOT_READY must exit with a non-zero code.

Cycles are rebuilt from NPZ. `cycles_path` is empty by design.
SpikingNN.core is included under GPL-3 (`02_code/SpikingNN/LICENSE`).
"""


def _link_tree(src: Path, dst: Path) -> int:
    n = 0
    if not src.exists():
        return 0
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            n += 1
            continue
        try:
            os.link(f, out)
        except OSError:
            shutil.copy2(f, out)
        n += 1
    return n


def copy_code(run: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    dst = run / "02_code" / "experiment"
    dst.mkdir(parents=True, exist_ok=True)
    for pkg in CODE_PKGS:
        s, d = PROJECT_ROOT / "experiment" / pkg, dst / pkg
        if s.exists():
            if d.exists():
                shutil.rmtree(d)
            shutil.copytree(s, d, ignore=ignore)
    for name in CODE_FILES:
        s = PROJECT_ROOT / "experiment" / name
        if s.exists():
            shutil.copy2(s, dst / name)
    core_src = PROJECT_ROOT / "SpikingNN" / "src" / "SpikingNN"
    core_dst = run / "02_code" / "SpikingNN" / "src" / "SpikingNN"
    if core_src.exists():
        if core_dst.exists():
            shutil.rmtree(core_dst)
        shutil.copytree(core_src, core_dst, ignore=ignore)
        lic = PROJECT_ROOT / "SpikingNN" / "LICENSE"
        if lic.exists():
            shutil.copy2(lic, run / "02_code" / "SpikingNN" / "LICENSE")
    (run / "11_reproducibility" / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (run / "11_reproducibility" / "reproduce.md").write_text(
        REPRODUCE.replace("{run_id}", run.name), encoding="utf-8"
    )


def _zip_part(run: Path, zp: Path, pred) -> dict:
    import time
    tmp = zp.with_name(f"{zp.name}.{os.getpid()}.partial")
    if tmp.exists():
        try:
            tmp.unlink()
        except PermissionError:
            tmp = zp.with_name(f"{zp.name}.{os.getpid()}.{os.urandom(2).hex()}.partial")
    n = 0
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for f in run.rglob("*"):
            if (not f.is_file() or "__pycache__" in f.parts or f.suffix == ".pyc"
                    or f.name.endswith(".partial") or f.name.endswith(".lzma_tmp")):
                continue
            rel = f.relative_to(run)
            if pred(rel):
                arc = f"{run.name}/{rel.as_posix()}"
                if f.suffix.lower() == ".npz":
                    zf.write(f, arc, compress_type=zipfile.ZIP_STORED)
                else:
                    zf.write(f, arc, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
                n += 1
    for _ in range(8):
        try:
            if zp.exists():
                zp.unlink()
            tmp.replace(zp)
            break
        except PermissionError:
            time.sleep(2)
    else:
        if zp.exists():
            zp.unlink()
        tmp.replace(zp)
    return {"file": zp.name, "bytes": zp.stat().st_size, "sha256": sha256_file(zp), "n_members": n}


def main(run_dir=None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    copy_code(run)
    if not any((run / "traces").rglob("*.npz")):
        n = _link_tree(SRC_RUN / "traces", run / "traces")
        append_log(run, f"s09: linked traces {n}")
    parts = [
        _zip_part(run, PKG / f"{run.name}_tables_code_figures.zip",
                  lambda r: not r.as_posix().startswith("traces/")),
        _zip_part(run, PKG / f"{run.name}_traces_switch.zip", _is_switch_trace),
        _zip_part(run, PKG / f"{run.name}_traces_map.zip", _is_map_trace),
        _zip_part(run, PKG / f"{run.name}_traces_fact.zip", _is_fact_trace),
    ]
    over = [p for p in parts if int(p["bytes"]) > MAX_ARCHIVE_BYTES]
    if over:
        raise RuntimeError(f"archive exceeds 2 GiB: {over}")
    old_combo = PKG / f"{run.name}_traces_map_fact.zip"
    if old_combo.exists():
        old_combo.unlink()
    write_json(PKG / f"{run.name}_release_manifest.json", {
        "run_id": run.name,
        "code_version": CODE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parts": parts,
        "note": "SHA-256 of each ZIP is outside the ZIP (not self-referential). Each part is <= 2 GiB.",
        "max_archive_bytes": MAX_ARCHIVE_BYTES,
        "source_zips_untouched": True,
        "source_run_id": "20261015_200254_b6e22e42d245",
    })
    write_json(run / "11_reproducibility" / "package_parts.json", {
        "role": "part_list_without_own_sha",
        "note": "ZIP SHA-256 lives only in the external release_manifest.json. This file lists parts, not checksums.",
        "run_id": run.name,
        "code_version": CODE_VERSION,
        "parts": [{"file": p["file"], "n_members": p["n_members"]} for p in parts],
        "external_manifest": f"{run.name}_release_manifest.json",
    })
    append_log(run, f"s09: zips {[p['file'] for p in parts]}")
    return {"parts": parts}


if __name__ == "__main__":
    main()
