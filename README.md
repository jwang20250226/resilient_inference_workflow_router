# Resilient Inference Workflow Router

## Project overview

`resilient_inference_workflow_router` is a Python research prototype for routing multi-step machine learning inference workflows under latency, congestion, and partial-failure conditions. The project simulates request traffic for public-sector digital services and compares a simple operations heuristic against a learning-based resilient router.

The prototype is designed to be small enough to run on a laptop while still reflecting realistic engineering concerns in modern ML platforms: model pipeline orchestration, dependency fanout, request priority, GPU congestion, queue depth, network delay, cache behavior, and degraded fallback decisions.

## Research problem

Public-sector digital services increasingly depend on ML inference workflows, including document review, procurement-risk triage, eligibility screening, and citizen-support automation. These workflows often contain multiple steps and external dependencies. When cluster load, queue depth, or dependency failures increase, a static inference-routing policy can cause latency spikes or service degradation.

This repository studies one focused problem:

> Given a request and current platform state, recommend the most resilient inference route among embedded fast-path inference, standard remote serving, batch-queue remote serving, and degraded rule-based fallback.

## Why the topic matters

Reliable AI infrastructure is important for high-volume digital services where delays or outages can affect citizens, agencies, and public procurement operations. A routing layer that can adapt to workload shape and platform health may help maintain service continuity during congestion or partial failures.

This is not a production system. It is a reproducible research prototype showing how a technical idea can be converted into a clear dataset, baseline, improved method, metrics, visualizations, and documentation.

## Repository structure

```text
resilient_inference_workflow_router/
  README.md
  requirements.txt
  LICENSE
  .gitignore
  src/
    data_generator.py
    preprocessing.py
    baseline.py
    model.py
    evaluation.py
    visualization.py
  experiments/
    run_experiment.py
  docs/
    methodology.md
    limitations.md
    research_positioning.md
  tests/
    test_basic.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

Run the full reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
pytest
```

## Methodology summary

The experiment creates synthetic inference-workflow requests with features such as workflow type, request priority, graph depth, dependency fanout, model complexity, CPU/GPU utilization, queue depth, network latency, pod restart rate, dependency error rate, and cache hit rate.

The project compares:

1. **Rule-based baseline**: a deterministic router that uses common operational thresholds for congestion, instability, and urgency.
2. **Improved resilient learning router**: a lightweight gradient-boosting classifier that learns nonlinear interactions among workload shape, platform health, and routing choices.

Evaluation includes classification accuracy, balanced accuracy, macro F1, confusion matrix, classification report, and an operational proxy score where lower is better.

## Example output

After running the experiment, output files are written to `outputs/`:

```text
outputs/synthetic_workflow_requests.csv
outputs/route_recommendations.csv
outputs/metrics.json
outputs/metric_comparison.png
outputs/route_mix.png
```

Example console output:

```text
Experiment complete.
Baseline macro F1: 0.51
Improved macro F1: 0.88
Baseline operational score: 331.42
Improved operational score: 305.77
```

Exact values may vary slightly by Python and library version.

## Limitations

The dataset is synthetic and does not represent any real agency, vendor, citizen, or production platform. The operational score is a transparent research proxy rather than a validated production SLO metric. The routing labels are generated from a documented simulation rule, so external validation with real platform traces would be required before practical deployment.

## Future work

Future extensions could include online learning, drift detection, causal evaluation of routing interventions, integration with real Kubernetes/KServe telemetry, and a small replay simulator for incident scenarios.

## Disclaimer

This repository is a research prototype for demonstrating a focused technical implementation. It is not a production service, compliance product, procurement system, or operational recommendation engine.
