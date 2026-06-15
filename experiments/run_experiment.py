"""Run the complete resilient inference workflow routing experiment.

Usage:
    python experiments/run_experiment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline import RuleBasedRouter
from src.data_generator import GenerationConfig, save_workload
from src.evaluation import evaluate_router, save_metrics
from src.model import build_resilient_router
from src.preprocessing import split_features
from src.visualization import plot_metric_comparison, plot_route_mix


def main() -> None:
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)

    data_path = outputs / "synthetic_workflow_requests.csv"
    df = save_workload(data_path, GenerationConfig(n_requests=6000, random_state=42))
    x_train, x_test, y_train, y_test = split_features(df)

    baseline = RuleBasedRouter().fit(x_train, y_train)
    baseline_pred = baseline.predict(x_test)

    improved = build_resilient_router()
    improved.fit(x_train, y_train)
    improved_pred = improved.predict(x_test)

    baseline_metrics = evaluate_router("rule_based_baseline", y_test, baseline_pred, x_test)
    improved_metrics = evaluate_router("resilient_learning_router", y_test, improved_pred, x_test)
    metrics = {"baseline": baseline_metrics, "improved": improved_metrics}
    save_metrics(metrics, outputs / "metrics.json")

    predictions = x_test.copy()
    predictions["true_route"] = y_test.values
    predictions["baseline_prediction"] = baseline_pred
    predictions["improved_prediction"] = improved_pred
    predictions.to_csv(outputs / "route_recommendations.csv", index=False)

    plot_metric_comparison([baseline_metrics, improved_metrics], outputs / "metric_comparison.png")
    plot_route_mix(predictions, outputs / "route_mix.png")

    print("Experiment complete.")
    print(f"Dataset: {data_path}")
    print(f"Metrics: {outputs / 'metrics.json'}")
    print("Baseline macro F1:", round(baseline_metrics["macro_f1"], 4))
    print("Improved macro F1:", round(improved_metrics["macro_f1"], 4))
    print("Baseline operational score:", round(baseline_metrics["operational_score_lower_is_better"], 2))
    print("Improved operational score:", round(improved_metrics["operational_score_lower_is_better"], 2))


if __name__ == "__main__":
    main()
