"""00: Immutable audit of the 20261002 archive. Original files are not modified."""
from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from experiment.article1_muscle.common import PROJECT_ROOT, sha256_file, write_json
from experiment.config import API_VERSION, DT

PREV = PROJECT_ROOT / "article1_final_revision" / "20261002_215720_b6e22e42d245"
SPIKING = PROJECT_ROOT / "SpikingNN" / "src" / "SpikingNN"


def main(run_dir: Path) -> dict:
    audit = run_dir / "00_input_audit"
    audit.mkdir(parents=True, exist_ok=True)
    findings: dict = {
        "previous_package": str(PREV),
        "previous_exists": PREV.exists(),
        "spikingnn_src_exists": SPIKING.exists(),
        "native_dt_ms": DT,
        "api_version": API_VERSION,
    }
    if PREV.exists():
        param = PREV / "05_processed" / "param_sensitivity.csv"
        if param.exists():
            df = pd.read_csv(param)
            sub = df[(df["i_flex"] == 14.0) & (df["i_ext"] == 14.0)]
            rows = []
            for dt, g in sub.groupby("dt_ms"):
                rows.append(
                    {
                        "dt_ms": float(dt),
                        "n": int(len(g)),
                        "k_muscle": int(g["muscle_working"].sum()),
                        "mean_amp": float(0.5 * (g["muscle_amp_flex"] + g["muscle_amp_ext"]).mean()),
                        "mean_freq": float(g["muscle_freq_hz"].mean()),
                    }
                )
            findings["reproduced_dt_defect"] = rows
            z05 = sub[sub["dt_ms"] == 0.05]
            findings["dt05_all_amp_zero"] = bool(len(z05) and float((z05["muscle_amp_flex"] + z05["muscle_amp_ext"]).max()) == 0.0)
        mmap = PREV / "05_processed" / "static_map.csv"
        if mmap.exists():
            a = pd.read_csv(mmap)
            if "p_muscle" in a.columns:
                findings["n_nominal_muscle_p080"] = int((a["p_muscle"] >= 0.8).sum())
            if "p_muscle_ci_low" in a.columns:
                findings["n_strict_muscle_ci_low_080"] = int((a["p_muscle_ci_low"] >= 0.8).sum())
            if "p_joint" in a.columns:
                findings["n_joint_nominal"] = int((a["p_joint"] >= 0.8).sum())
                findings["joint_all_near_zero"] = bool(float(a["p_joint"].max()) < 0.05)
        trans = PREV / "06_statistics" / "03_transitions.json"
        if trans.exists():
            import json

            findings["old_transitions"] = json.loads(trans.read_text(encoding="utf-8"))
        (audit / "previous_manifest.json").write_text((PREV / "manifest.json").read_text(encoding="utf-8") if (PREV / "manifest.json").exists() else "{}", encoding="utf-8")
    proj = PROJECT_ROOT / "SpikingNN"
    proj_dst = run_dir / "02_code" / "SpikingNN_project"
    if SPIKING.exists() and not (proj_dst / "src" / "SpikingNN").exists():
        shutil.copytree(SPIKING, proj_dst / "src" / "SpikingNN", dirs_exist_ok=False, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("setup.py", "setup.cfg", "README.md"):
            src_f = proj / name
            if src_f.exists():
                shutil.copy2(src_f, proj_dst / name)
        findings["spikingnn_copied"] = True
        findings["spikingnn_install"] = "pip install -e 02_code/SpikingNN_project"
    else:
        findings["spikingnn_copied"] = (proj_dst / "src" / "SpikingNN").exists()
    glue = run_dir / "02_code" / "model_glue"
    glue.mkdir(parents=True, exist_ok=True)
    for name in ("fullsys.py", "network_wrapper.py", "network_config.py", "rybak2002_data.py", "stimulus.py", "config.py"):
        src_f = PROJECT_ROOT / "experiment" / name
        if src_f.exists():
            shutil.copy2(src_f, glue / name)
    findings["model_glue_copied"] = sorted(p.name for p in glue.glob("*.py"))
    (audit / "data_lineage.md").write_text(
        "\n".join(
            [
                "# Data lineage",
                "",
                "Rybak 2002 / Izhikevich 12-neuron network + adapted muscle (SpikingNN) → F_flex, F_ext → window metrics → muscle_working → maps/stats/figures/manuscript.",
                "",
                f"- Frozen previous package (not overwritten): `{PREV}`",
                f"- SpikingNN sources copied into `02_code/SpikingNN`: {findings.get('spikingnn_copied')}",
                "- CPG voltages are used only in the integrator diagnosis, not as article results.",
                "- joint_working in the previous package is zero on the map and must not be reused.",
            ]
        ),
        encoding="utf-8",
    )
    rows = []
    for f in sorted(audit.rglob("*")):
        if f.is_file() and f.stat().st_size < 40_000_000:
            rows.append({"path": str(f.relative_to(audit)).replace("\\", "/"), "bytes": f.stat().st_size, "sha256": sha256_file(f)})
    if rows:
        pd.DataFrame(rows).to_csv(audit / "input_manifest.csv", index=False)
    write_json(audit / "audit_findings.json", findings)
    (audit / "audit_initial.md").write_text("# Initial audit\n\n" + "\n".join(f"- `{k}`: {v}" for k, v in findings.items()), encoding="utf-8")
    return findings
