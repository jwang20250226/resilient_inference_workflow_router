# Limitations

This repository is intentionally scoped as a research prototype.

## Synthetic data

The dataset is synthetic. It does not include real citizen data, agency data, production telemetry, or confidential platform traces. The generator is useful for reproducibility and method demonstration, but it cannot prove production performance.

## Simplified routing space

The router chooses among four simplified routes. Real inference platforms may include many more choices, including model version selection, hardware-aware scheduling, regional routing, quantized model selection, retry policy tuning, or tenant-level isolation.

## No real Kubernetes integration

The prototype uses Kubernetes-like and KServe-like concepts, but it does not connect to a real cluster. This keeps the project lightweight and laptop-runnable, but limits operational realism.

## Proxy metrics

The operational score is a transparent proxy. It is not a validated SLO, cost, fairness, compliance, or reliability metric. Real deployment would require historical traces, incident labels, service-level objectives, and human review.

## No personal or sensitive data

The project deliberately avoids using real personal data. This makes the prototype safer and easier to reproduce, but it means the evaluation cannot address all data-quality and governance issues present in real public-sector environments.
