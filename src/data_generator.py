"""Synthetic workload and cluster-state generator for inference workflow routing.

The generated data represents public-sector digital-service requests that need
multi-step ML inference workflows, such as eligibility screening, fraud-risk
triage, document classification, and citizen-support automation. It does not
contain real personal data.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GenerationConfig:
    n_requests: int = 6000
    random_state: int = 42


WORKFLOW_TYPES = [
    "benefit_eligibility",
    "procurement_risk_triage",
    "permit_document_review",
    "citizen_service_agent",
]

ROUTES = [
    "embedded_fast_path",
    "remote_kserve_standard",
    "remote_batch_queue",
    "degraded_rule_based_fallback",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_workload(config: GenerationConfig = GenerationConfig()) -> pd.DataFrame:
    """Create a reproducible synthetic inference-orchestration dataset.

    Each row is a request plus current cluster state. The label is the route that
    minimizes a cost function balancing latency, availability, accuracy utility,
    and operational cost.
    """
    rng = np.random.default_rng(config.random_state)
    n = config.n_requests

    workflow = rng.choice(WORKFLOW_TYPES, size=n, p=[0.30, 0.25, 0.25, 0.20])
    priority = rng.choice(["routine", "standard", "urgent"], size=n, p=[0.45, 0.40, 0.15])
    input_tokens = rng.gamma(shape=4.0, scale=180.0, size=n).clip(80, 2800)
    graph_depth = rng.integers(2, 8, size=n)
    dependency_fanout = rng.integers(1, 6, size=n)
    needs_tool_call = rng.binomial(1, p=np.where(workflow == "citizen_service_agent", 0.75, 0.35))
    model_complexity = rng.choice([1, 2, 3], size=n, p=[0.35, 0.45, 0.20])

    cpu_util = rng.beta(2.2, 2.6, size=n)
    gpu_util = rng.beta(2.0, 2.8, size=n)
    queue_depth = rng.poisson(lam=18 + 45 * gpu_util + 18 * (priority == "urgent"), size=n)
    network_ms = rng.normal(loc=22 + 25 * cpu_util, scale=8, size=n).clip(4, 120)
    pod_restart_rate = rng.beta(1.2, 12.0, size=n)
    dependency_error_rate = rng.beta(1.1, 18.0, size=n)
    cache_hit_rate = rng.beta(4.0, 2.5, size=n)

    # Simulated expected route outcomes before choosing the optimal label.
    base_latency = 45 + 0.035 * input_tokens + 18 * graph_depth + 12 * dependency_fanout
    complexity_penalty = 35 * model_complexity + 40 * needs_tool_call
    congestion = 85 * gpu_util + 2.3 * queue_depth + 40 * pod_restart_rate

    embedded_latency = base_latency * 0.55 + 55 * model_complexity + 95 * needs_tool_call + 70 * cpu_util - 45 * cache_hit_rate
    standard_latency = base_latency * 0.78 + complexity_penalty * 0.80 + 1.10 * congestion + network_ms
    batch_latency = base_latency * 0.95 + 0.25 * congestion + 65 - 20 * cache_hit_rate
    fallback_latency = base_latency * 0.45 + 35 + 18 * dependency_fanout

    failure_pressure = _sigmoid(-3.0 + 2.2 * pod_restart_rate + 2.8 * dependency_error_rate + 1.6 * gpu_util + 0.015 * queue_depth)
    embedded_failure = failure_pressure * (0.45 + 0.18 * (model_complexity == 3))
    standard_failure = failure_pressure * (0.75 + 0.20 * (dependency_fanout > 3))
    batch_failure = failure_pressure * 0.55
    fallback_failure = failure_pressure * 0.20

    accuracy_loss = {
        "embedded_fast_path": 0.045 + 0.055 * (model_complexity == 3) + 0.055 * (needs_tool_call == 1),
        "remote_kserve_standard": 0.012 + np.zeros(n),
        "remote_batch_queue": 0.018 + np.zeros(n),
        "degraded_rule_based_fallback": 0.16 + 0.05 * (needs_tool_call == 1),
    }
    latency_matrix = np.vstack([embedded_latency, standard_latency, batch_latency, fallback_latency]).T
    failure_matrix = np.vstack([embedded_failure, standard_failure, batch_failure, fallback_failure]).T
    loss_matrix = np.vstack([accuracy_loss[r] for r in ROUTES]).T

    urgent_weight = np.where(priority == "urgent", 1.8, np.where(priority == "standard", 1.2, 1.0))
    route_bias = np.array([18.0, -55.0, 45.0, 55.0])
    cost_matrix = urgent_weight[:, None] * latency_matrix + 520 * failure_matrix + 820 * loss_matrix + route_bias
    route_id = np.argmin(cost_matrix, axis=1)

    observed_latency = latency_matrix[np.arange(n), route_id] + rng.normal(0, 18, size=n)
    observed_failure = rng.binomial(1, failure_matrix[np.arange(n), route_id].clip(0, 0.85))
    sla_ms = np.where(priority == "urgent", 260, np.where(priority == "standard", 420, 650))
    sla_met = (observed_latency < sla_ms) & (observed_failure == 0)

    df = pd.DataFrame(
        {
            "workflow_type": workflow,
            "priority": priority,
            "input_tokens": input_tokens.round(2),
            "graph_depth": graph_depth,
            "dependency_fanout": dependency_fanout,
            "needs_tool_call": needs_tool_call,
            "model_complexity": model_complexity,
            "cpu_util": cpu_util.round(4),
            "gpu_util": gpu_util.round(4),
            "queue_depth": queue_depth,
            "network_ms": network_ms.round(2),
            "pod_restart_rate": pod_restart_rate.round(4),
            "dependency_error_rate": dependency_error_rate.round(4),
            "cache_hit_rate": cache_hit_rate.round(4),
            "recommended_route": [ROUTES[i] for i in route_id],
            "observed_latency_ms": observed_latency.round(2),
            "sla_met": sla_met.astype(int),
        }
    )
    return df


def save_workload(path: str | Path, config: GenerationConfig = GenerationConfig()) -> pd.DataFrame:
    """Generate and persist the synthetic dataset."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_workload(config)
    df.to_csv(path, index=False)
    return df


if __name__ == "__main__":
    save_workload(Path("outputs") / "synthetic_workflow_requests.csv")
