"""NPZ inventory: CSV path columns are evidence of use; npz_inventory.csv is not."""
from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

import pandas as pd

from experiment.article1_g_closeout.checks import scan_path_columns
from experiment.article1_g_closeout.common import SRC_ZIPS, append_log, write_json
from experiment.article1_g_closeout.s00_setup import current_run


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_trace(val: str) -> str | None:
    s = str(val).replace("\\", "/")
    if "traces/" in s:
        return "traces/" + s.split("traces/", 1)[1]
    if s.startswith("traces/"):
        return s
    if s.endswith(".npz"):
        return s
    return None


def used_from_csv(run: Path) -> dict[str, list[str]]:
    """Map traces/...npz -> list of derived CSV that reference it. Inventory file is excluded."""
    _, _, refs = scan_path_columns(run)
    used: dict[str, list[str]] = defaultdict(list)
    # scan_path_columns already skips npz_inventory.csv
    pathish = ("path", "trace", "file", "npz")
    for csvp in run.rglob("*.csv"):
        if "__pycache__" in csvp.parts or "02_code" in csvp.parts:
            continue
        rel = csvp.relative_to(run).as_posix()
        if rel.endswith("npz_inventory.csv"):
            continue
        try:
            df = pd.read_csv(csvp, nrows=0)
        except Exception:
            continue
        cols = [c for c in df.columns if str(c).lower().endswith(pathish) or c in ("trace", "cycles_path", "source_file")]
        if not cols:
            continue
        try:
            d = pd.read_csv(csvp, usecols=cols, low_memory=False)
        except Exception:
            continue
        for c in cols:
            for v in d[c].dropna().astype(str):
                t = _norm_trace(v)
                if t:
                    used[t].append(f"{rel}:{c}")
    for r in refs:
        t = _norm_trace(r)
        if t and t not in used:
            used[t].append("scan_path_columns")
    return {k: sorted(set(v)) for k, v in used.items()}


def source_zip_byte_duplicates() -> dict:
    """Document 600 byte-identical NPZ that live in two source ZIPs (do not modify those ZIPs)."""
    import zipfile
    by_name = defaultdict(list)
    for zp in SRC_ZIPS:
        if not zp.exists():
            continue
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                if name.endswith(".npz"):
                    by_name[name.split("/", 1)[-1] if "/" in name else name].append(
                        {"zip": zp.name, "member": name, "crc": info.CRC, "bytes": info.file_size}
                    )
    dual = []
    for key, locs in by_name.items():
        zips = {x["zip"] for x in locs}
        if len(zips) >= 2:
            dual.append({"npz_tail": key, "locations": locs})
    return {
        "n_names_in_two_source_zips": len(dual),
        "note": "194611 traces_switch and traces_map_fact both contained traces/fixsig*. "
                "This is documented, not treated as two independent samples.",
        "sample": dual[:8],
    }


def main(run: Path | None = None) -> dict:
    run = Path(run) if run else current_run()
    used = used_from_csv(run)
    rows = []
    root = run / "traces"
    n_switch_unref = 0
    if root.exists():
        for f in sorted(root.rglob("*.npz")):
            rel = f.relative_to(run).as_posix()
            refs = used.get(rel, [])
            if refs:
                status, reason = "used", ";".join(refs[:6])
            else:
                status = "unused_source_material"
                if rel.startswith("traces/switch/"):
                    n_switch_unref += 1
                    reason = ("Switch NPZ copied from the source package; no derived CSV path column "
                              "references it. Not evidence of use. Kept so the input set stays complete.")
                elif rel.startswith("traces/fixsig"):
                    reason = ("Fixed-σ NPZ present as source material; referenced only if a CSV path column names it.")
                elif "dt_f02" in rel:
                    reason = "New F02 dt trace; link from dt_f02_runs.csv if that table lists this path."
                else:
                    reason = ("Present as source/stage material; not referenced by an active CSV path column "
                              "other than npz_inventory.csv (which is not evidence of use).")
            rows.append({"npz": rel, "bytes": f.stat().st_size, "sha256": _sha(f),
                         "status": status, "derived_from": reason})
    pd.DataFrame(rows).to_csv(run / "11_reproducibility" / "npz_inventory.csv", index=False)
    # intra-run byte duplicates
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r["sha256"]].append(r["npz"])
    intra = {h: ps for h, ps in by_hash.items() if len(ps) > 1}
    src_dup = source_zip_byte_duplicates()
    summary = {
        "n": len(rows),
        "n_used": int(sum(1 for r in rows if r["status"] == "used")),
        "n_unused_documented": int(sum(1 for r in rows if r["status"] == "unused_source_material")),
        "n_switch_unref": n_switch_unref,
        "n_intra_run_duplicate_hash_groups": len(intra),
        "inventory_is_not_evidence_of_use": True,
        "source_zip_duplicates": src_dup,
        "note": "used = named in a derived CSV/analysis other than npz_inventory.csv itself.",
    }
    write_json(run / "11_reproducibility" / "npz_inventory_summary.json", summary)
    write_json(run / "11_reproducibility" / "source_zip_npz_duplicates.json", src_dup)
    append_log(run, f"inventory n={len(rows)} used={summary['n_used']} unused={summary['n_unused_documented']} "
               f"switch_unref={n_switch_unref}")
    return summary


if __name__ == "__main__":
    main()
