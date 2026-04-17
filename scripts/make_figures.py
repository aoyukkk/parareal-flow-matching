from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch

from _common import latest_run_dir
from parareal_gen.reporting.figures import plot_gmm_samples, plot_scaling_curves, plot_speedup_curve


def _safe_torch_load(path: Path, map_location: str = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _latest_scaling_metrics() -> Path | None:
    latest = latest_run_dir("gmm2d_fm", "scaling")
    if latest is None:
        return None
    candidate = latest / "aggregated_metrics.csv"
    return candidate if candidate.exists() else None


def _latest_error_csv() -> Path | None:
    latest = latest_run_dir("gmm2d_fm", "parareal")
    if latest is None:
        return None
    candidate = latest / "parareal_errors.csv"
    return candidate if candidate.exists() else None


def _plot_convergence_curve(error_csv: Path, output_path: Path) -> None:
    with open(error_csv, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    iterations = [int(row["iteration"]) for row in rows]
    errors = [float(row["endpoint_relative_l2_error"]) for row in rows]
    sns.set_theme(style="whitegrid", context="paper")
    plt.figure(figsize=(3.3, 2.4))
    sns.lineplot(x=iterations, y=errors, marker="o", linewidth=1.8, color="#9b2226")
    plt.xlabel("Parareal Iteration")
    plt.ylabel("Endpoint Relative L2 Error")
    plt.savefig(output_path, bbox_inches="tight", dpi=320)
    plt.close()


def _plot_cifar_sampling_comparison(train_dir: Path, sampling_dir: Path, output_path: Path) -> None:
    preview = plt.imread(train_dir / "preview_samples.png")
    serial = plt.imread(sampling_dir / "serial_samples.png")
    parareal = plt.imread(sampling_dir / "parareal_samples.png")
    figure, axes = plt.subplots(1, 3, figsize=(6.8, 2.4))
    panels = [preview, serial, parareal]
    titles = ["EMA Preview", "Serial Sampling", "Parareal Sampling"]
    for axis, image, title in zip(axes, panels, titles):
        axis.imshow(image)
        axis.set_title(title)
        axis.axis("off")
    figure.savefig(output_path, bbox_inches="tight", dpi=320)
    plt.close(figure)


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _plot_cifar_runtime_curve(summary_paths: list[Path], output_path: Path) -> None:
    rows = []
    for summary_path in summary_paths:
        summary = _load_json(summary_path)
        rows.append(
            {
                "world_size": int(summary.get("world_size", 1)),
                "serial_time": float(summary.get("serial_time", 0.0)),
                "parareal_time": float(summary.get("parareal_time", 0.0)),
            }
        )
    rows = sorted(rows, key=lambda item: item["world_size"])
    if not rows:
        return
    sns.set_theme(style="whitegrid", context="paper")
    figure, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    world_sizes = [row["world_size"] for row in rows]
    serial_times = [row["serial_time"] for row in rows]
    parareal_times = [row["parareal_time"] for row in rows]
    ratios = [serial / parareal if parareal > 0.0 else 0.0 for serial, parareal in zip(serial_times, parareal_times)]
    sns.lineplot(x=world_sizes, y=parareal_times, marker="o", linewidth=1.8, color="#005f73", ax=axes[0], label="Parareal")
    sns.lineplot(x=world_sizes, y=serial_times, marker="s", linewidth=1.8, color="#bb3e03", ax=axes[0], label="Serial")
    axes[0].set_xlabel("Number of Processes")
    axes[0].set_ylabel("Wall-clock Time (s)")
    sns.lineplot(x=world_sizes, y=ratios, marker="o", linewidth=1.8, color="#0a9396", ax=axes[1])
    axes[1].set_xlabel("Number of Processes")
    axes[1].set_ylabel("Serial / Parareal")
    figure.savefig(output_path, bbox_inches="tight", dpi=320)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate publication-ready figures from the latest experiment outputs.")
    parser.add_argument("--metrics-csv", default=None, help="Optional scaling metrics CSV.")
    parser.add_argument("--serial-dir", default=None, help="Optional serial run directory.")
    parser.add_argument("--parareal-dir", default=None, help="Optional Parareal run directory.")
    parser.add_argument("--output-dir", default="reports/figures", help="Figure output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = Path(args.metrics_csv) if args.metrics_csv else _latest_scaling_metrics()
    if metrics_csv is not None and metrics_csv.exists():
        plot_speedup_curve(metrics_csv, output_dir / "gmm_speedup_curve.pdf")
        plot_scaling_curves(metrics_csv, output_dir / "gmm_scaling_curves.pdf")

    serial_dir = Path(args.serial_dir) if args.serial_dir else latest_run_dir("gmm2d_fm", "serial")
    parareal_dir = Path(args.parareal_dir) if args.parareal_dir else latest_run_dir("gmm2d_fm", "parareal")
    if serial_dir is not None and parareal_dir is not None:
        reference_samples = _safe_torch_load(serial_dir / "reference_samples.pt")
        serial_samples = _safe_torch_load(serial_dir / "samples.pt")
        parareal_samples = _safe_torch_load(parareal_dir / "samples.pt")
        plot_gmm_samples(reference_samples, serial_samples, parareal_samples, output_dir / "gmm_sample_quality.pdf")

    error_csv = _latest_error_csv()
    if error_csv is not None:
        _plot_convergence_curve(error_csv, output_dir / "gmm_parareal_convergence.pdf")

    cifar_train_dir = latest_run_dir("cifar10_fm", "train")
    candidate_dirs = [
        Path("storage/runs/cifar10_fm/sampling/report_sampling"),
        Path("storage/runs/cifar10_fm/sampling/report_sampling_mpi2"),
        Path("storage/runs/cifar10_fm/sampling/report_sampling_mpi4"),
        Path("storage/runs/cifar10_fm/sampling/report_sampling_mpi7"),
    ]
    available_dirs = [path for path in candidate_dirs if path.exists()]
    cifar_sampling_dir = available_dirs[-1] if available_dirs else latest_run_dir("cifar10_fm", "sampling")
    if cifar_train_dir is not None and cifar_sampling_dir is not None:
        required = [
            cifar_train_dir / "preview_samples.png",
            cifar_sampling_dir / "serial_samples.png",
            cifar_sampling_dir / "parareal_samples.png",
        ]
        if all(path.exists() for path in required):
            _plot_cifar_sampling_comparison(cifar_train_dir, cifar_sampling_dir, output_dir / "cifar_sampling_comparison.pdf")
    summary_paths = [path / "summary.json" for path in available_dirs if (path / "summary.json").exists()]
    if summary_paths:
        _plot_cifar_runtime_curve(summary_paths, output_dir / "cifar_sampling_runtime.pdf")

    print(f"Figures written to: {output_dir}")


if __name__ == "__main__":
    main()