# Methodology

## Objective

The objective is to evaluate whether a lightweight learning-based router can outperform a transparent heuristic baseline for resilient ML inference-workflow routing.

## Synthetic data design

The generator creates request-level and platform-level features that are common in ML inference infrastructure:

- workflow type
- request priority
- input size
- graph depth
- dependency fanout
- whether tool calls are needed
- model complexity
- CPU/GPU utilization
- queue depth
- network latency
- pod restart rate
- dependency error rate
- cache hit rate

The generator then simulates expected latency, failure pressure, and quality loss for four candidate routes:

1. embedded fast-path inference
2. standard remote KServe-style serving
3. remote batch queue
4. degraded rule-based fallback

The selected label is the route with the lowest simulated cost after balancing latency, failure risk, and accuracy/quality loss.

## Baseline method

The baseline is a rule-based router. It uses fixed thresholds to select fallback during instability, embedded inference for urgent simple requests, batch routing under high congestion, and standard remote serving otherwise.

This baseline is intentionally simple. It represents a plausible first operational policy before a team introduces a learned router.

## Improved method

The improved method uses a scikit-learn pipeline with one-hot encoding, standard scaling, and a HistGradientBoostingClassifier. The model is lightweight but captures nonlinear feature interactions, such as:

- urgent requests with simple model requirements may benefit from embedded inference;
- high queue depth may make batch routing preferable for non-urgent requests;
- pod restarts and dependency errors may justify degraded fallback;
- cache hit rate may reduce the cost of fast-path execution.

## Evaluation metrics

The experiment reports:

- accuracy
- balanced accuracy
- macro F1
- confusion matrix
- classification report
- operational proxy score, where lower is better

Macro F1 is emphasized because routing classes may be imbalanced. The operational proxy score provides a second lens that is closer to infrastructure decision quality, though it is still a simulation metric.

## Reproducibility

The default experiment uses a fixed random seed. Running:

```bash
python experiments/run_experiment.py
```

will regenerate the dataset, train both approaches, write metrics, and save visualizations.
