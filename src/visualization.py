"""Visualization utilities for experiment outputs."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd


def plot_metric_comparison(metrics: List[Dict[str, object]], output_path: str | Path) -> None:
    df = pd.DataFrame(metrics)
    cols = ["accuracy", "balanced_accuracy", "macro_f1"]
    ax = df.set_index("model")[cols].plot(kind="bar", figsize=(8, 5))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Route Classification Performance")
    ax.legend(loc="lower right")
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_route_mix(predictions: pd.DataFrame, output_path: str | Path) -> None:
    counts = predictions["improved_prediction"].value_counts().sort_index()
    ax = counts.plot(kind="bar", figsize=(8, 5))
    ax.set_ylabel("Number of requests")
    ax.set_title("Improved Router Recommendation Mix")
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
