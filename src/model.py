"""Improved learning-based resilient workflow router."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.preprocessing import build_pipeline


def build_resilient_router(model_type: str = "random_forest"):
    """Build a lightweight improved model.

    HistGradientBoosting is the default because it captures nonlinear interactions
    among workload shape, cluster congestion, and failure signals while remaining
    fast on a laptop.
    """
    if model_type == "logistic":
        estimator = LogisticRegression(max_iter=600, class_weight="balanced")
    elif model_type == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=120,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
    else:
        estimator = HistGradientBoostingClassifier(
            max_iter=220,
            learning_rate=0.055,
            max_leaf_nodes=24,
            l2_regularization=0.04,
            random_state=42,
        )
    return build_pipeline(estimator)
