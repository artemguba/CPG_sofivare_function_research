"""Recompress NPZ with LZMA. Unlink first so hardlinked 194611 traces are not overwritten."""
from __future__ import annotations

import argparse
import io
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import zipfile


def _one(path: str) -> tuple[str, int, int, str]:
    p = Path(path)
    old = p.stat().st_size
    try:
        with zipfile.ZipFile(p) as zf:
            infos = zf.infolist()
            if infos and all(i.compress_type == zipfile.ZIP_LZMA for i in infos):
                return str(p), old, old, "already"
        with np.load(p) as rec:
            arrs = {k: np.array(rec[k], copy=True) for k in rec.files}
    except Exception as exc:
        return str(p), old, old, f"skip:{type(exc).__name__}"
    tmp = p.with_name(p.name + f".{os.getpid()}.lzma_tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_LZMA, allowZip64=True) as zf:
        for k, a in arrs.items():
            bio = io.BytesIO()
            np.save(bio, a)
            zf.writestr(f"{k}.npy", bio.getvalue())
    new = tmp.stat().st_size
    if new >= old:
        tmp.unlink(missing_ok=True)
        return str(p), old, old, "keep"
    err = ""
    for _ in range(6):
        try:
            p.unlink()
            tmp.replace(p)
            return str(p), old, new, "ok"
        except PermissionError as exc:
            err = type(exc).__name__
            import time
            time.sleep(0.2)
    tmp.unlink(missing_ok=True)
    return str(p), old, old, f"locked:{err}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--n-jobs", type=int, default=12)
    args = p.parse_args()
    run = Path(args.run_dir).resolve()
    files = [str(f) for f in (run / "traces").rglob("*.npz")]
    print(f"npz={len(files)} n_jobs={args.n_jobs}", flush=True)
    old_sum = new_sum = n_changed = 0
    notes: dict[str, int] = {}
    with ProcessPoolExecutor(max_workers=max(1, args.n_jobs)) as ex:
        futs = [ex.submit(_one, f) for f in files]
        for i, fut in enumerate(as_completed(futs), 1):
            _, o, n, st = fut.result()
            old_sum += o
            new_sum += n
            notes[st.split(":")[0]] = notes.get(st.split(":")[0], 0) + 1
            if n < o:
                n_changed += 1
            if i % 500 == 0 or i == len(files):
                print(f"{i}/{len(files)} changed={n_changed} {notes} "
                      f"MB {old_sum/1e6:.1f}->{new_sum/1e6:.1f}", flush=True)
    print(f"done changed={n_changed} bytes {old_sum}->{new_sum} "
          f"saved={old_sum-new_sum} notes={notes}", flush=True)


if __name__ == "__main__":
    main()
