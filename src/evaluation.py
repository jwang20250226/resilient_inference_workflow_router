"""Evaluation metrics for workflow routing experiments."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix

ROUTE_LATENCY_PROXY = {
    "embedded_fast_path": 0.78,
    "remote_kserve_standard": 1.00,
    "remote_batch_queue": 1.18,
    "degraded_rule_based_fallback": 0.62,
}
ROUTE_RISK_PROXY = {
    "embedded_fast_path": 0.08,
    "remote_kserve_standard": 0.06,
    "remote_batch_queue": 0.045,
    "degraded_rule_based_fallback": 0.14,
}


def estimate_operational_score(x_test: pd.DataFrame, y_pred: np.ndarray) -> float:
    """Lower is better: approximate operational cost of predictions.

    The score combines latency pressure, cluster congestion, and degradation risk.
    It is not a real production metric; it is a transparent proxy for research use.
    """
    base = 150 + 0.04 * x_test["input_tokens"].to_numpy() + 20 * x_test["graph_depth"].to_numpy()
    congestion = 60 * x_test["gpu_util"].to_numpy() + 1.6 * x_test["queue_depth"].to_numpy()
    route_latency = np.array([ROUTE_LATENCY_PROXY[r] for r in y_pred])
    route_risk = np.array([ROUTE_RISK_PROXY[r] for r in y_pred])
    priority_weight = np.where(x_test["priority"].to_numpy() == "urgent", 1.5, 1.0)
    return float(np.mean(priority_weight * (base + congestion) * route_latency + 350 * route_risk))


def evaluate_router(name: str, y_true, y_pred, x_test: pd.DataFrame) -> Dict[str, object]:
    """Compute classification and operational-proxy metrics."""
    labels = sorted(pd.Series(y_true).unique().tolist())
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "operational_score_lower_is_better": estimate_operational_score(x_test, y_pred),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }


def save_metrics(metrics: Dict[str, object], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
