"""Negative controls: each injected defect must FAIL. Not shipped in the release."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from experiment.article1_g_closeout.checks import (
    check_f02, check_f05, check_manifest, check_paths_and_npz, check_rebuild_diff,
    check_stat_tables, run_all_tests,
)
from experiment.article1_g_closeout.common import F05_FORBIDDEN_SHAM, write_json
from experiment.article1_g_closeout.s00_setup import current_run


def _copy_needed(run: Path, tmp: Path):
    for rel in (
        "06_statistics/switch_protocol.csv",
        "06_statistics/switch_cycle_bands.csv",
        "06_statistics/switch_early_contrasts.csv",
        "06_statistics/factorial_effects_frozen.csv",
        "figure_data/figF05_plot_manifest.json",
        "figure_data/figF05_plot_data.csv",
        "figure_data/figF02_diag.csv",
        "07_figure_source_data/figF05_plot_data.csv",
        "07_figure_source_data/figF05_plot_manifest.json",
        "05_processed/switch_runs.csv",
        "05_processed/map_runs.csv",
        "11_reproducibility/npz_inventory.csv",
        "12_qa/rebuild_diff.csv",
        "12_qa/rebuild_tol.json",
        "04_numerics/dt_f02_status.csv",
        "04_numerics/dt_choice.csv",
        "04_numerics/claim_gate.json",
    ):
        s, d = run / rel, tmp / rel
        if s.exists():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)


def _case(name, tests, expect_fail=True):
    fails = [t for t in tests if t["status"] == "FAIL"]
    not_ready = any(t["status"] == "FAIL" for t in tests)
    ok = bool(fails) if expect_fail else (not fails)
    return {"case": name, "expected": "NOT_READY" if expect_fail else "PASS",
            "observed": "FAIL" if fails else "PASS", "n_fail": len(fails),
            "sample": fails[:4], "ok": ok, "not_ready": not_ready}


def main() -> dict:
    run = current_run()
    cases = []

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_f05_"))
    _copy_needed(run, tmp)
    man_p = tmp / "figure_data" / "figF05_plot_manifest.json"
    data_p = tmp / "figure_data" / "figF05_plot_data.csv"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    for p in man.get("panels") or []:
        if p.get("panel_id") == "boundary_fwd":
            p["sham"] = F05_FORBIDDEN_SHAM
            p["keys"]["sham_end"] = {"transition": F05_FORBIDDEN_SHAM, "control_type": "sham_end", "metric": "C"}
    man_p.write_text(json.dumps(man, indent=2), encoding="utf-8")
    plot = pd.read_csv(data_p)
    m = (plot.panel_id == "boundary_fwd") & (plot.series_role == "sham_end")
    plot.loc[m, "source_transition"] = F05_FORBIDDEN_SHAM
    plot.loc[m & (plot.cycle_index == 0) & (plot.metric == "C"), "median"] = 0.26800
    plot.to_csv(data_p, index=False)
    cases.append(_case("wrong_F05_sham_sham_120_120", check_f05(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_f05c_"))
    _copy_needed(run, tmp)
    data_p = tmp / "figure_data" / "figF05_plot_data.csv"
    plot = pd.read_csv(data_p)
    m = (plot.panel_id == "boundary_fwd") & (plot.series_role == "switch") & (plot.metric == "C") & (plot.cycle_index == 5)
    if m.any():
        plot.loc[m, "median"] = float(plot.loc[m, "median"].iloc[0]) + 0.5
        plot.to_csv(data_p, index=False)
    cases.append(_case("corrupt_F05_cycle", check_f05(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_f02_"))
    _copy_needed(run, tmp)
    fp = tmp / "figure_data" / "figF02_diag.csv"
    g = pd.read_csv(fp)
    g.loc[g.i_flex.between(30, 50), "line_segment_id"] = "illegal_through_38_41"
    g.loc[g.i_flex.between(30, 50), "connected"] = 1
    g.loc[g.i_flex.between(30, 50), "dt_confirmed"] = 1
    g.to_csv(fp, index=False)
    cases.append(_case("F02_join_37_to_42", check_f02(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_f02s_"))
    _copy_needed(run, tmp)
    fp = tmp / "figure_data" / "figF02_diag.csv"
    g = pd.read_csv(fp)
    g.loc[g.i_flex.between(33.5, 34.5), "dt_confirmed"] = 1
    g.to_csv(fp, index=False)
    st = tmp / "04_numerics" / "dt_f02_status.csv"
    if st.exists():
        d = pd.read_csv(st)
        d.loc[d.i_flex.between(33.5, 34.5), "overall"] = "fail"
        d.to_csv(st, index=False)
    cases.append(_case("corrupt_F02_status", check_f02(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_path_"))
    _copy_needed(run, tmp)
    sp = tmp / "05_processed" / "switch_runs.csv"
    sw = pd.read_csv(sp, low_memory=False)
    sw.loc[sw.index[0], "trace"] = r"C:\Users\User\old_machine\traces\x.npz"
    sw.to_csv(sp, index=False)
    tpath = check_paths_and_npz(tmp)
    failp = [t for t in tpath if t["status"] == "FAIL"]
    cases.append(_case("absolute_active_path", failp if failp else tpath))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_npz_"))
    _copy_needed(run, tmp)
    sp = tmp / "05_processed" / "switch_runs.csv"
    sw = pd.read_csv(sp, low_memory=False)
    sw.loc[sw.index[0], "trace"] = "traces/switch/__deleted_negative_test__.npz"
    sw.to_csv(sp, index=False)
    cases.append(_case("delete_npz_ref", check_paths_and_npz(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_sha_"))
    dummy = tmp / "dummy.zip"
    dummy.write_bytes(b"PK\x03\x04not-a-real-zip-but-hashed")
    man = {
        "run_id": "dummy", "code_version": "x",
        "parts": [{"file": dummy.name, "bytes": 1, "sha256": "0" * 64, "n_members": 0}],
    }
    mp = tmp / "dummy_release_manifest.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    tsha = check_manifest(tmp, mp)
    cases.append(_case("wrong_checksum", tsha))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_man_"))
    _copy_needed(run, tmp)
    tman = check_manifest(tmp, None)
    cases.append(_case("missing_manifest", tman))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_zipb_"))
    zp = tmp / "flip.zip"
    zp.write_bytes(b"PK\x03\x04" + b"\x00" * 64)
    man = {"run_id": tmp.name, "code_version": "x",
           "parts": [{"file": "flip.zip", "bytes": zp.stat().st_size,
                      "sha256": "a" * 64, "n_members": 1}]}
    mp = tmp / "flip_release_manifest.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    # flip a byte
    raw = bytearray(zp.read_bytes())
    raw[10] ^= 0xFF
    zp.write_bytes(bytes(raw))
    cases.append(_case("zip_byte_flip", check_manifest(tmp, mp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_fact_"))
    _copy_needed(run, tmp)
    fp = tmp / "06_statistics" / "factorial_effects_frozen.csv"
    if fp.exists():
        fx = pd.read_csv(fp)
        if "lo" in fx.columns and len(fx):
            fx.loc[fx.index[0], "lo"] = 1e9
            fx.to_csv(fp, index=False)
    # drop rows to trigger n!=50
    if fp.exists():
        fx = pd.read_csv(fp)
        fx.iloc[1:].to_csv(fp, index=False)
    cases.append(_case("corrupt_factorial_interval", check_stat_tables(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_early_"))
    _copy_needed(run, tmp)
    ep = tmp / "06_statistics" / "switch_early_contrasts.csv"
    if ep.exists():
        c = pd.read_csv(ep)
        if "diff_mean" in c.columns and len(c):
            c["diff_mean"] = pd.NA
            c.to_csv(ep, index=False)
    cases.append(_case("corrupt_early_contrast", check_stat_tables(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_map_"))
    _copy_needed(run, tmp)
    rd = tmp / "12_qa" / "rebuild_diff.csv"
    if rd.exists():
        d = pd.read_csv(rd)
        # corrupt a previously row-level map metric if present, else inject FAIL
        hit = d[d.metric.astype(str) == "C"]
        if len(hit):
            d.loc[hit.index[0], "status"] = "FAIL"
            d.loc[hit.index[0], "abs_diff"] = 9.9
        else:
            d = pd.concat([d, pd.DataFrame([{"item": "map_neg", "metric": "C", "status": "FAIL",
                                             "abs_diff": 9, "tol": 1e-9}])], ignore_index=True)
        d.to_csv(rd, index=False)
    cases.append(_case("corrupt_map_metric", check_rebuild_diff(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    tmp = Path(tempfile.mkdtemp(prefix="qa_neg_inv_"))
    _copy_needed(run, tmp)
    ip = tmp / "11_reproducibility" / "npz_inventory.csv"
    if ip.exists():
        inv = pd.read_csv(ip)
        inv["status"] = "used"
        inv.to_csv(ip, index=False)
    cases.append(_case("self_referential_inventory", check_paths_and_npz(tmp)))
    shutil.rmtree(tmp, ignore_errors=True)

    all_ok = all(c["ok"] for c in cases)
    out = {"all_negative_controls_failed_as_expected": all_ok, "cases": cases,
           "note": "Test substitutions were applied only in temporary copies and are not in the release."}
    write_json(run / "12_qa" / "qa_negative_controls.json", out)
    return out


if __name__ == "__main__":
    main()
