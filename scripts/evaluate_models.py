"""Reproducible CPU held-out evaluation for ImpactTrace ML collision predictors.

Computes SHA-256 digests, held-out classification accuracy / macro-F1,
regression MAE / RMSE / R^2, and baseline comparisons for the bundled
PlanetCollisionDataset models (datasetL, datasetC, datasetS).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from impacttrace.config import settings


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_dou_dataset(name: str, csv_name: str, features: list[str], filter_b: bool = False) -> dict:
    path = settings.dou_dataset_path(csv_name)
    df = pd.read_csv(path)
    if filter_b and "b" in df.columns:
        df = df[df["b"] > 0.1].copy()

    y_cls = df["class"].to_numpy(dtype=np.int64)
    X = df[features].to_numpy(dtype=np.float64)
    y_mlr = df["M_lr"].to_numpy(dtype=np.float64)
    y_zlr = df["Z_lr"].to_numpy(dtype=np.float64)

    X_tr, X_te, yc_tr, yc_te, ym_tr, ym_te, yz_tr, yz_te = train_test_split(
        X, y_cls, y_mlr, y_zlr, test_size=0.2, random_state=42, stratify=y_cls
    )

    clf = HistGradientBoostingClassifier(max_iter=200, random_state=42).fit(X_tr, yc_tr)
    dummy_clf = DummyClassifier(strategy="most_frequent").fit(X_tr, yc_tr)
    yc_pred = clf.predict(X_te)
    yc_base = dummy_clf.predict(X_te)

    reg_m = HistGradientBoostingRegressor(max_iter=200, random_state=42).fit(X_tr, ym_tr)
    dummy_m = DummyRegressor(strategy="median").fit(X_tr, ym_tr)
    ym_pred = np.clip(reg_m.predict(X_te), 0.0, None)
    ym_base = dummy_m.predict(X_te)

    valid_z = np.isfinite(yz_tr) & (ym_tr > 0.0)
    valid_z_te = np.isfinite(yz_te) & (ym_te > 0.0)
    reg_z = HistGradientBoostingRegressor(max_iter=200, random_state=42).fit(X_tr[valid_z], yz_tr[valid_z])
    yz_pred = np.clip(reg_z.predict(X_te[valid_z_te]), 0.0, 1.0)

    return {
        "model_id": name,
        "csv_file": csv_name,
        "sha256": sha256_file(path)[:16],
        "rows_total": int(len(df)),
        "rows_test": int(len(X_te)),
        "features": features,
        "classification": {
            "accuracy": round(float(accuracy_score(yc_te, yc_pred)), 4),
            "macro_f1": round(float(f1_score(yc_te, yc_pred, average="macro")), 4),
            "baseline_majority_accuracy": round(float(accuracy_score(yc_te, yc_base)), 4),
        },
        "regression_m_lr": {
            "mae_m_earth": round(float(mean_absolute_error(ym_te, ym_pred)), 4),
            "rmse_m_earth": round(float(root_mean_squared_error(ym_te, ym_pred)), 4),
            "r2": round(float(r2_score(ym_te, ym_pred)), 4),
            "baseline_median_mae": round(float(mean_absolute_error(ym_te, ym_base)), 4),
        },
        "regression_z_lr": {
            "mae_fraction": round(float(mean_absolute_error(yz_te[valid_z_te], yz_pred)), 4),
            "r2": round(float(r2_score(yz_te[valid_z_te], yz_pred)), 4),
        },
    }


def main() -> None:
    """Run held-out evaluation on all bundled Dou et al. datasets and save JSON artifact."""
    results = [
        evaluate_dou_dataset("dou_datasetL_v1", "datasetL.csv", ["M_tar", "gamma", "b", "v_mutual"], filter_b=True),
        evaluate_dou_dataset("dou_datasetC_v1", "datasetC.csv", ["M_tar", "gamma", "b", "v_mutual", "ztarg", "zimp"]),
        evaluate_dou_dataset("dou_datasetS_v1", "datasetS.csv", ["M_tar", "gamma", "b", "v_mutual", "spin_speed"]),
    ]
    out_path = Path(__file__).resolve().parents[1] / "docs" / "evaluation_results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
