"""Versioned model registry and lap-time prediction with unseen-event validation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd


def train_and_evaluate_lap_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "LapTimeSeconds",
    group_col: str = "EventName",
) -> Dict[str, Any]:
    """Train a ridge-regularized linear lap-time model using unseen-group split.

    Compares against a mean-baseline predictor and prevents data leakage.
    """
    needed = set(feature_cols) | {target_col, group_col}
    if df is None or df.empty or not needed.issubset(df.columns):
        raise ValueError("Dataset is empty or missing required columns.")

    clean = df.dropna(subset=list(needed)).copy()
    groups = clean[group_col].unique()
    if len(groups) < 2:
        raise ValueError("Need at least 2 distinct events/groups for unseen-event validation.")

    split = max(1, int(len(groups) * 0.8))
    train_df = clean[clean[group_col].isin(groups[:split])]
    test_df = clean[clean[group_col].isin(groups[split:])]

    X_tr = train_df[feature_cols].astype(float).to_numpy()
    y_tr = train_df[target_col].astype(float).to_numpy()
    X_te = test_df[feature_cols].astype(float).to_numpy()
    y_te = test_df[target_col].astype(float).to_numpy()

    # Add intercept & small L2 regularization
    X_tr_b = np.column_stack([np.ones(len(X_tr)), X_tr])
    X_te_b = np.column_stack([np.ones(len(X_te)), X_te])
    reg = 1e-4 * np.eye(X_tr_b.shape[1])
    reg[0, 0] = 0.0
    weights = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ y_tr)

    y_pred = X_te_b @ weights
    baseline_pred = np.full_like(y_te, float(np.mean(y_tr)))

    def _metrics(y_true, y_hat):
        err = y_true - y_hat
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        return {"mae": mae, "rmse": rmse, "r2": r2}

    return {
        "model_type": "ridge_linear_regression",
        "features": feature_cols,
        "target": target_col,
        "group_col": group_col,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "weights": weights.tolist(),
        "test_metrics": _metrics(y_te, y_pred),
        "baseline_metrics": _metrics(y_te, baseline_pred),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def save_model_artifact(model_info: Dict[str, Any], output_dir: str | Path = "models/registry") -> Path:
    """Save versioned model metadata and weights to the model registry."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"lap_time_model_{ts}.json"
    path.write_text(json.dumps(model_info, indent=2), encoding="utf-8")
    return path
