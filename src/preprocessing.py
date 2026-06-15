"""Preprocessing helpers for route-classification experiments."""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "recommended_route"
DROP_COLUMNS = ["observed_latency_ms", "sla_met"]
CATEGORICAL_FEATURES = ["workflow_type", "priority"]
NUMERIC_FEATURES = [
    "input_tokens",
    "graph_depth",
    "dependency_fanout",
    "needs_tool_call",
    "model_complexity",
    "cpu_util",
    "gpu_util",
    "queue_depth",
    "network_ms",
    "pod_restart_rate",
    "dependency_error_rate",
    "cache_hit_rate",
]


def split_features(df: pd.DataFrame):
    """Return train/test matrices and labels with a stratified split."""
    x = df.drop(columns=[TARGET] + DROP_COLUMNS)
    y = df[TARGET]
    return train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)


def build_preprocessor() -> ColumnTransformer:
    """Create a lightweight preprocessing pipeline."""
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def build_pipeline(estimator) -> Pipeline:
    """Combine preprocessing with a scikit-learn estimator."""
    return Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
