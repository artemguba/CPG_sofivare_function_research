"""Train corrected static (5 s) and dynamic (2 s) M models in 0–20 pA."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from experiment.article1_additional.common import PROJECT_ROOT, resolve_run_dir, write_json
from experiment.ml_metrics import compute_plv_features_fast

import sys

BUNDLE = PROJECT_ROOT / "portable_mode_pipeline_bundle"
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))
from gb_compare_muscle_features import build_feature_matrix


MANIFEST = PROJECT_ROOT / "output" / "data" / "labeling_manifest_dc.csv"
MUSCLE_DIR = PROJECT_ROOT / "output" / "data" / "muscles_labeling_dc"
PRIMARY_M = 0.70
RNG = 20260924


def _model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=5,
        max_iter=250,
        learning_rate=0.05,
        min_samples_leaf=10,
        l2_regularization=1e-3,
        random_state=RNG,
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _feature_row(
    source: pd.Series,
    t: np.ndarray,
    flex: np.ndarray,
    ext: np.ndarray,
    segment_id: str,
) -> dict:
    feats = compute_plv_features_fast(t, flex, ext)
    return {
        "muscle_csv_file": source["muscle_csv_file"],
        "amplitude": float(source["amplitude"]),
        "seed": int(source["seed"]),
        "mark": str(source["mark"]),
        "segment_id": segment_id,
        "n_samples_trace": int(len(t)),
        **feats,
    }


def extract_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(MANIFEST)
    manifest = manifest[
        manifest["mark"].isin(["anti_phase", "not_anti_phase"])
        & manifest["amplitude"].between(0.0, 20.0)
    ].copy()
    static_rows: list[dict] = []
    dynamic_rows: list[dict] = []
    for _, row in manifest.iterrows():
        data = pd.read_csv(MUSCLE_DIR / str(row["muscle_csv_file"]))
        t = data["t"].to_numpy(dtype=float)
        flex = data["F_flex"].to_numpy(dtype=float)
        ext = data["F_ext"].to_numpy(dtype=float)
        static_rows.append(_feature_row(row, t, flex, ext, "full_5s"))

        t_rel = t - t[0]
        for start_ms in (0.0, 1500.0, 3000.0):
            mask = (t_rel >= start_ms) & (t_rel < start_ms + 2000.0)
            dynamic_rows.append(
                _feature_row(
                    row,
                    t[mask],
                    flex[mask],
                    ext[mask],
                    f"{int(start_ms)}_{int(start_ms + 2000.0)}ms",
                )
            )
    return pd.DataFrame(static_rows), pd.DataFrame(dynamic_rows)


def train_one(df: pd.DataFrame, window_ms: int, model_path: Path) -> dict:
    X, feature_names = build_feature_matrix(df, impute=False)
    y = (df["mark"].astype(str) == "anti_phase").astype(int).to_numpy()
    groups = df["amplitude"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RNG)
    oof_base = np.full(len(df), np.nan, dtype=float)
    fold_rows = []
    for fold, (train, test) in enumerate(splitter.split(X, y, groups), start=1):
        estimator = _model()
        estimator.fit(X[train], y[train])
        pred = estimator.predict_proba(X[test])[:, 1]
        oof_base[test] = pred
        phase = pd.to_numeric(
            df.iloc[test]["phase_shift_hilbert_deg"],
            errors="coerce",
        ).to_numpy()
        phase_distance = np.abs((phase - 180.0 + 180.0) % 360.0 - 180.0)
        plv = pd.to_numeric(df.iloc[test]["plv_hilbert"], errors="coerce").to_numpy()
        pred_gated = np.where(
            np.isfinite(phase)
            & (phase_distance <= 30.0)
            & np.isfinite(plv)
            & (plv >= 0.70),
            pred,
            0.0,
        )
        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "auc": float(roc_auc_score(y[test], pred_gated)),
                "accuracy_050": float(accuracy_score(y[test], pred_gated >= 0.50)),
                "accuracy_070": float(accuracy_score(y[test], pred_gated >= PRIMARY_M)),
            }
        )

    phase_all = pd.to_numeric(df["phase_shift_hilbert_deg"], errors="coerce").to_numpy()
    plv_all = pd.to_numeric(df["plv_hilbert"], errors="coerce").to_numpy()
    phase_distance_all = np.abs((phase_all - 180.0 + 180.0) % 360.0 - 180.0)
    oof = np.where(
        np.isfinite(phase_all) & (phase_distance_all <= 30.0),
        np.where(np.isfinite(plv_all) & (plv_all >= 0.70), oof_base, 0.0),
        0.0,
    )

    estimator = _model()
    estimator.fit(X, y)
    bundle = {
        "estimator": estimator,
        "feature_names": feature_names,
        "positive_label": "anti_phase",
        "negative_label": "not_anti_phase",
        "preprocessing": "nan_native_v2",
        "metric_version": "corrected_phase_activity_gate_v4",
        "phase_gate_deg": 30.0,
        "plv_gate_min": 0.70,
        "training": {
            "n_samples": int(len(df)),
            "n_source_traces": int(df["muscle_csv_file"].nunique()),
            "n_positive": int(y.sum()),
            "current_domain_pA": [0.0, 20.0],
            "window_ms": window_ms,
            "cv_group": "amplitude",
            "primary_threshold": PRIMARY_M,
        },
    }
    joblib.dump(bundle, model_path, compress=3)
    df = df.copy()
    df["M_base_oof"] = oof_base
    df["M_oof"] = oof
    df.to_csv(model_path.with_name(model_path.stem + "_features.csv"), index=False)
    return {
        "model": str(model_path),
        "sha256": _sha256(model_path),
        "window_ms": window_ms,
        "n": int(len(df)),
        "n_source_traces": int(df["muscle_csv_file"].nunique()),
        "n_positive": int(y.sum()),
        "oof_auc": float(roc_auc_score(y, oof)),
        "oof_auc_before_phase_gate": float(roc_auc_score(y, oof_base)),
        "oof_accuracy_050": float(accuracy_score(y, oof >= 0.50)),
        "oof_accuracy_070": float(accuracy_score(y, oof >= PRIMARY_M)),
        "confusion_050": confusion_matrix(y, oof >= 0.50).tolist(),
        "confusion_070": confusion_matrix(y, oof >= PRIMARY_M).tolist(),
        "folds": fold_rows,
        "M_oof_quantiles": {
            label: {
                str(q): float(np.quantile(oof[df["mark"].to_numpy() == label], q))
                for q in (0.0, 0.1, 0.5, 0.9, 1.0)
            }
            for label in ("anti_phase", "not_anti_phase")
        },
    }


def main(run_dir: Path | None = None) -> dict:
    run_dir = run_dir or resolve_run_dir()
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    static, dynamic = extract_features()
    static_path = model_dir / "histgb_corrected_static_5s.joblib"
    dynamic_path = model_dir / "histgb_corrected_dynamic_2s.joblib"
    payload = {
        "metric_version": "corrected_phase_activity_gate_v4",
        "training_domain": "0-20 pA",
        "static": train_one(static, 5000, static_path),
        "dynamic": train_one(dynamic, 2000, dynamic_path),
        "guards": {
            "inactive_plv_is_nan": True,
            "phase_peak_uses_relative_lag": True,
            "hilbert_edges_trimmed_ms": 250,
            "native_nan_histgb": True,
            "cv_grouped_by_amplitude": True,
            "anti_phase_gate_deg": 30.0,
            "plv_gate_min": 0.70,
        },
    }
    write_json(run_dir / "stats" / "00_corrected_metric_training.json", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()
    print(json.dumps(main(Path(args.run_dir) if args.run_dir else None), indent=2))
