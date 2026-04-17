from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch

from .plot_style import SINGLE_COLUMN_WIDTH, TWO_COLUMN_WIDTH, apply_publication_style


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def plot_speedup_curve(metrics_csv: str | Path, output_path: str | Path) -> None:
    apply_publication_style()
    rows = _read_csv(metrics_csv)
    world_sizes = [int(row["world_size"]) for row in rows]
    speedups = [float(row["speedup_ratio"]) for row in rows]
    plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 2.4))
    sns.lineplot(x=world_sizes, y=speedups, marker="o", linewidth=1.8, color="#005f73")
    plt.xlabel("Number of GPUs / MPI Ranks")
    plt.ylabel("Speedup Ratio")
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def plot_scaling_curves(metrics_csv: str | Path, output_path: str | Path) -> None:
    apply_publication_style()
    rows = _read_csv(metrics_csv)
    world_sizes = [int(row["world_size"]) for row in rows]
    speedups = [float(row["speedup_ratio"]) for row in rows]
    efficiencies = [float(row["scaling_efficiency"]) for row in rows]
    errors = [float(row["convergence_error"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(TWO_COLUMN_WIDTH, 2.6))
    sns.lineplot(x=world_sizes, y=efficiencies, marker="o", linewidth=1.8, color="#0a9396", ax=axes[0])
    axes[0].set_xlabel("Number of GPUs / MPI Ranks")
    axes[0].set_ylabel("Scaling Efficiency")
    sns.lineplot(x=world_sizes, y=errors, marker="s", linewidth=1.8, color="#bb3e03", ax=axes[1])
    axes[1].set_xlabel("Number of GPUs / MPI Ranks")
    axes[1].set_ylabel("Convergence Error")
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_gmm_samples(
    reference_samples: torch.Tensor,
    serial_samples: torch.Tensor,
    parareal_samples: torch.Tensor,
    output_path: str | Path,
) -> None:
    apply_publication_style()
    figure, axes = plt.subplots(1, 3, figsize=(TWO_COLUMN_WIDTH, 2.4), sharex=True, sharey=True)
    payloads = [reference_samples, serial_samples, parareal_samples]
    titles = ["Target GMM", "Serial Solver", "Parareal Solver"]
    colors = ["#3d405b", "#005f73", "#ee9b00"]
    for axis, samples, title, color in zip(axes, payloads, titles, colors):
        axis.scatter(samples[:, 0].cpu(), samples[:, 1].cpu(), s=6, alpha=0.28, c=color)
        axis.set_title(title)
        axis.set_xlabel("x")
    axes[0].set_ylabel("y")
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)