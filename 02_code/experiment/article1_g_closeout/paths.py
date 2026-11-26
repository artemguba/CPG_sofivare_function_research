from __future__ import annotations

import os
from pathlib import Path


def rel_trace(val) -> str:
    if not isinstance(val, str) or not val.strip():
        return ""
    s = val.replace("\\", "/")
    if "traces/" in s:
        return "traces/" + s.split("traces/", 1)[1]
    return s


def is_absolute_active_path(val: str) -> bool:
    if not val or not str(val).strip():
        return False
    s = str(val).replace("\\", "/")
    if s.startswith(("C:", "D:", "E:", "/Users/", "/home/", "/tmp/")):
        return True
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        return True
    if "Users/" in s or ".venv" in s:
        return True
    return False


def resolve_trace(run: Path, rel: str) -> Path | None:
    """Resolve a path inside the run directory only (no old SRC_RUN, no other machines)."""
    if not rel:
        return None
    rel = rel_trace(rel)
    if is_absolute_active_path(rel) and os.environ.get("ARTICLE1_ALLOW_ABS") != "1":
        return None
    p = (run / rel).resolve()
    try:
        p.relative_to(run.resolve())
    except ValueError:
        return None
    if p.exists():
        return p
    return None


def load_npz(run: Path, rel: str):
    p = resolve_trace(run, rel)
    if p is None:
        return None
    import numpy as np
    with np.load(p, allow_pickle=False) as z:
        return {"t_ms": np.array(z["t_ms"]), "F_flex": np.array(z["F_flex"]), "F_ext": np.array(z["F_ext"])}


def run_id_row(stage, jf, je, seed, dt, mode) -> str:
    return f"{stage}_JF{jf:g}_JE{je:g}_s{int(seed)}_dt{dt:g}_{mode}"
