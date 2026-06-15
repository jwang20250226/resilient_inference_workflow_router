"""Baseline route selector.

The baseline is intentionally simple: a deterministic rule system that resembles
common operational heuristics used before learning-based routing is introduced.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class RuleBasedRouter:
    """Heuristic route classifier based on congestion and request urgency."""

    def fit(self, x: pd.DataFrame, y=None):
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        routes = []
        for _, row in x.iterrows():
            high_instability = row["pod_restart_rate"] > 0.16 or row["dependency_error_rate"] > 0.13
            high_congestion = row["gpu_util"] > 0.72 or row["queue_depth"] > 85
            simple_request = row["model_complexity"] == 1 and row["needs_tool_call"] == 0

            if high_instability:
                route = "degraded_rule_based_fallback"
            elif row["priority"] == "urgent" and simple_request:
                route = "embedded_fast_path"
            elif high_congestion and row["priority"] != "urgent":
                route = "remote_batch_queue"
            else:
                route = "remote_kserve_standard"
            routes.append(route)
        return np.array(routes)
