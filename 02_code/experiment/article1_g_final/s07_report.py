"""Three-verdict report; copy code; zip (traces on disk + manifest)."""
from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from experiment.article1_g_final.common import (
    N_DENSE, N_DT, N_FACT, N_SURVEY, N_SWITCH, PKG, PROJECT_ROOT, SEED_DT0, SEED_SURVEY0,
    SEED_SWITCH0, append_log, git_state, sha256_file, write_json,
)
from experiment.article1_g_final.s00_setup import current_run


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _csv(run: Path, rel: str) -> pd.DataFrame:
    p = run / rel
    return pd.read_csv(p, low_memory=False) if p.exists() else pd.DataFrame()


def verdicts(run: Path) -> dict:
    dt = _j(run / "06_statistics" / "dt_choice.json")
    settle = _j(run / "06_statistics" / "settle_choice.json")
    synth = _j(run / "03_tests" / "synth_measure.json")
    pts = _csv(run, "05_processed/map_points.csv")
    sw = _csv(run, "06_statistics/switch_summary.csv")
    fact = _csv(run, "05_processed/factorial_points.csv")
    ina = _j(run / "06_statistics" / "inactive_points.json")
    excl = dt.get("excluded_from_boundary") or []
    return {
        "dt_main_ms": dt.get("dt_main_ms"),
        "dt_reason": dt.get("reason"),
        "dt_excluded": excl,
        "synth_pass": synth.get("all_pass"),
        "synth_failed": synth.get("failed"),
        "n_map_points": int(len(pts)),
        "n_inactive_confirmed": ina.get("n"),
        "settle_use": settle.get("use_in_article"),
        "settle_rule": settle.get("chosen"),
        "switch_summary": sw.to_dict("records") if len(sw) else [],
        "n_fact_rows": int(len(fact)),
        "map_modes": pts["mode_type"].value_counts().to_dict() if len(pts) and "mode_type" in pts else {},
    }


def write_ms(run: Path, ans: dict) -> None:
    v1 = f"""# Verdict 1 — confirmed map features

dt_main={ans.get('dt_main_ms')} ms ({ans.get('dt_reason')}).
Measured cells only: n_points={ans.get('n_map_points')}. Mode counts: {ans.get('map_modes')}.
Inactive (Wilson lo>=0.80): {ans.get('n_inactive_confirmed')} points. (4,4) is not a rest onset.
Diagonal 34-46 and pre-registered branch gaps: see map_points.csv (n, class shares with Wilson 95%, bootstrap CI of medians).
Do not call unmeasured intervals a continuous region.
"""
    v2 = f"""# Verdict 2 — depends on noise or dt

Excluded from boundary claims (dt CI not inside tolerance): {ans.get('dt_excluded')}.
Factorial current vs noise: factorial_points.csv. If the high-I branch exists only when sigma scales with |I|, label it joint current+noise, not mean current alone.
Sensitivity sigma=0 and sigma=(0.05,0.05) are extra tests, not the factorial.
g_close/atlas archives used dt=0.025 or 0.0125 with n=12-60 — exploratory, not pooled into this map.
"""
    use = ans.get("settle_use")
    v3 = f"""# Verdict 3 — transitions vs independent sham

Settle rule chosen={ans.get('settle_rule')}, use_in_article={use}.
If use_in_article is false, drop quantitative settle-time claims; keep 0-400 ms raw forces and per-cycle trajectories.
Switch summary: {ans.get('switch_summary')}
Censoring is right-censoring. Absence of a significant late-vs-stationary test is not proof of match.
Phase-of-switch: phase_runs.csv if present (optional extra).
"""
    report = f"""# Theme G final calculations (13.10.2026)

Package `{run.name}`. Negative results are valid outcomes.

Synth measurement tests: pass={ans.get('synth_pass')} failed={ans.get('synth_failed')}

{v1}

{v2}

{v3}

Reproduce:
`SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g_final.run_all --n-jobs 12`
"""
    (run / "10_manuscript" / "verdict_map.md").write_text(v1, encoding="utf-8")
    (run / "10_manuscript" / "verdict_noise_dt.md").write_text(v2, encoding="utf-8")
    (run / "10_manuscript" / "verdict_transitions.md").write_text(v3, encoding="utf-8")
    (run / "10_manuscript" / "report.md").write_text(report, encoding="utf-8")
    (run / "final_report.md").write_text(report, encoding="utf-8")
    write_json(run / "10_manuscript" / "answers.json", ans)


def main(run_dir=None) -> dict:
    run = Path(run_dir) if run_dir else current_run()
    ans = verdicts(run)
    write_ms(run, ans)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for pkg in ("article1_g_final", "article1_muscle", "article1_g_close", "article1_g_ext", "article1_map200"):
        src = PROJECT_ROOT / "experiment" / pkg
        dst = run / "02_code" / "experiment" / pkg
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst, ignore=ignore)
    write_json(run / "11_reproducibility" / "seeds.json", {
        "dt0": SEED_DT0, "n_dt": N_DT, "survey0": SEED_SURVEY0, "n_survey": N_SURVEY,
        "n_dense": N_DENSE, "fact0_n": N_FACT, "switch0": SEED_SWITCH0, "n_switch": N_SWITCH,
    })
    (run / "11_reproducibility" / "reproduce.md").write_text(
        "& .\\SpikingNN\\.venv\\Scripts\\python.exe -m experiment.article1_g_final.run_all --n-jobs 12\n",
        encoding="utf-8",
    )
    tr_root = run / "traces"
    n_tr = 0
    if tr_root.exists():
        n_tr = sum(1 for _ in tr_root.rglob("*.npz"))
    write_json(run / "11_reproducibility" / "traces_manifest.json", {
        "n_npz": n_tr, "note": "full (t,F_F,F_E) at 1 ms on disk; zip may omit traces if large",
    })
    zip_path = PKG / f"{run.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in run.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                if "traces" in f.parts:
                    continue
                zf.write(f, f.relative_to(run.parent))
    zinfo = {"path": str(zip_path), "bytes": zip_path.stat().st_size, "sha256": sha256_file(zip_path), "traces_npz": n_tr}
    write_json(run / "11_reproducibility" / "zip.json", zinfo)
    write_json(run / "12_qa" / "readiness.json", {"status": "ready_as_g_final", "answers": ans, "zip": zinfo})
    write_json(run / "manifest.json", {"run_id": run.name, "created_at": datetime.now(timezone.utc).isoformat()})
    write_json(run / "11_reproducibility" / "git_state.json", git_state())
    append_log(run, f"s07: sha256={zinfo['sha256']} traces={n_tr}")
    return zinfo


if __name__ == "__main__":
    main()
