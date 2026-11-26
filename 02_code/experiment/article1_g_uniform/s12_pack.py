"""Copy code, split ZIP archives <= 2 GiB, external SHA-256 manifest, reproduce.md."""
from __future__ import annotations

import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from experiment.article1_g_uniform.common import CODE_VERSION, PKG, PROJECT_ROOT
from experiment.article1_g_uniform.s00_setup import current_run
from experiment.article1_muscle.common import append_log, sha256_file, write_json

# Hard cap: strictly less than 2 GB (SI). Telegram/Drive reject ≥ 2_000_000_000.
MAX_ARCHIVE_BYTES = 2_000_000_000
# Split target with UI/header margin so listings show ~1.90 GB, not 2.00 GB.
PACK_TARGET_BYTES = 1_900_000_000
# ZIP local/central headers add ~200 B per NPZ.
ZIP_HEADER_PER_FILE = 256
ZIP_FIXED_OVERHEAD = 2 * 1024 * 1024
CODE_PKGS = ("article1_g_uniform", "article1_g_closeout", "article1_g_final", "article1_muscle",
             "article1_g_close", "article1_g_ext", "article1_map200", "article1_g")
CODE_FILES = ("fullsys.py", "network_config.py", "network_wrapper.py", "rybak2002_data.py", "__init__.py")
REQUIREMENTS = """numpy==2.5.0
pandas==3.0.3
matplotlib==3.11.0
scipy==1.18.0
joblib==1.5.3
"""
REPRODUCE = """# Clean-directory verification

Work from the transferred ZIP files and the external `{run_id}_release_manifest.json`.
Relative paths only. Do not point PYTHONPATH at the original project tree.

```
python -m venv .venv_verify
.\\ .venv_verify\\Scripts\\python.exe -m pip install -r {run_id}\\11_reproducibility\\requirements.txt
$env:PYTHONPATH = (Resolve-Path .\\{run_id}\\02_code).Path
$env:ARTICLE1_RUN = (Resolve-Path .\\{run_id}).Path
.\\ .venv_verify\\Scripts\\python.exe -m experiment.article1_g_uniform.s13_rebuild
.\\ .venv_verify\\Scripts\\python.exe -m experiment.article1_g_uniform.s09_figures
.\\ .venv_verify\\Scripts\\python.exe -m experiment.article1_g_uniform.s10_verify
```

A missing module, SHA-256 mismatch, or NOT_READY must exit with a non-zero code.
"""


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
        REPRODUCE.replace("{run_id}", run.name), encoding="utf-8")


def _zip_files(run: Path, zp: Path, files: list[Path]) -> dict:
    tmp = zp.with_name(f"{zp.name}.{os.getpid()}.partial")
    n = 0
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as zf:
        for f in files:
            if not f.is_file():
                continue
            rel = f.relative_to(run)
            arc = f"{run.name}/{rel.as_posix()}"
            if f.suffix.lower() == ".npz":
                zf.write(f, arc, compress_type=zipfile.ZIP_STORED)
            else:
                zf.write(f, arc, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            n += 1
    if zp.exists():
        zp.unlink()
    tmp.replace(zp)
    return {"file": zp.name, "bytes": zp.stat().st_size, "sha256": sha256_file(zp), "n_members": n}


def _est_zip_bytes(n_files: int, data_bytes: int) -> int:
    return data_bytes + ZIP_HEADER_PER_FILE * n_files + ZIP_FIXED_OVERHEAD


def _split_traces(run: Path) -> list[dict]:
    traces = [f for f in (run / "traces").rglob("*.npz") if f.is_file()]
    traces.sort()
    parts = []
    batch, batch_bytes, idx = [], 0, 1
    for f in traces:
        sz = f.stat().st_size
        would = _est_zip_bytes(len(batch) + 1, batch_bytes + sz)
        if batch and would >= PACK_TARGET_BYTES:
            zp = PKG / f"{run.name}_traces_{idx:02d}.zip"
            rec = _zip_files(run, zp, batch)
            if int(rec["bytes"]) >= MAX_ARCHIVE_BYTES:
                raise RuntimeError(f"{zp.name} is {rec['bytes']} bytes, need < {MAX_ARCHIVE_BYTES}")
            parts.append(rec)
            batch, batch_bytes, idx = [], 0, idx + 1
        batch.append(f)
        batch_bytes += sz
    if batch:
        zp = PKG / f"{run.name}_traces_{idx:02d}.zip"
        rec = _zip_files(run, zp, batch)
        if int(rec["bytes"]) >= MAX_ARCHIVE_BYTES:
            raise RuntimeError(f"{zp.name} is {rec['bytes']} bytes, need < {MAX_ARCHIVE_BYTES}")
        parts.append(rec)
    return parts


def file_sha_table(run: Path) -> None:
    rows = []
    for f in run.rglob("*"):
        if not f.is_file() or "__pycache__" in f.parts:
            continue
        rel = f.relative_to(run).as_posix()
        if rel.startswith("traces/"):
            continue
        rows.append({"path": rel, "bytes": f.stat().st_size, "sha256": sha256_file(f)})
    pd_rows = __import__("pandas").DataFrame(rows)
    pd_rows.to_csv(run / "11_reproducibility" / "file_sha256.csv", index=False)


def main(run_dir=None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    copy_code(run)
    file_sha_table(run)
    tables = _zip_files(
        run, PKG / f"{run.name}_tables_code_figures.zip",
        [f for f in run.rglob("*") if f.is_file() and "traces" not in f.relative_to(run).parts
         and "__pycache__" not in f.parts],
    )
    traces = _split_traces(run)
    parts = [tables, *traces]
    over = [p for p in parts if int(p["bytes"]) >= MAX_ARCHIVE_BYTES]
    if over:
        raise RuntimeError(f"archive is not strictly < 2 GB: {over}")
    stale = {p.name for p in PKG.glob(f"{run.name}_traces_*.zip")} - {p["file"] for p in traces}
    for name in stale:
        (PKG / name).unlink(missing_ok=True)
    man = {
        "run_id": run.name,
        "code_version": CODE_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "parts": parts,
        "note": "SHA-256 of each ZIP is outside the ZIP. Paths inside the kit are relative. Each part is strictly < 2_000_000_000 bytes.",
        "max_archive_bytes": MAX_ARCHIVE_BYTES,
        "source_run_id": "20261016_154317_b6e22e42d245",
        "source_zips_untouched": True,
    }
    write_json(PKG / f"{run.name}_release_manifest.json", man)
    write_json(run / "11_reproducibility" / "package_parts.json", {
        "run_id": run.name, "parts": [{"file": p["file"], "n_members": p["n_members"]} for p in parts],
        "external_manifest": f"{run.name}_release_manifest.json",
    })
    append_log(run, f"s12: zips {[p['file'] for p in parts]}")
    return {"parts": parts}


if __name__ == "__main__":
    main()
