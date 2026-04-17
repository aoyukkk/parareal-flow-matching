from __future__ import annotations

import argparse
import json
from pathlib import Path

from _common import latest_run_dir
from parareal_gen.reporting.latex_tables import export_metrics_table, format_booktabs_table


def _load_summary(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)


def _format_ratio(numerator: float, denominator: float) -> str:
    return f"{(numerator / denominator):.4f}" if denominator > 0.0 else "0.0000"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export booktabs tables from the latest experiment outputs.")
    parser.add_argument("--metrics-csv", default=None, help="Optional aggregated metrics CSV path.")
    parser.add_argument("--output-dir", default="reports/tables", help="Output directory for .tex tables.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    latest_scaling = latest_run_dir("gmm2d_fm", "scaling")
    metrics_csv = Path(args.metrics_csv) if args.metrics_csv else (latest_scaling / "aggregated_metrics.csv" if latest_scaling else None)
    if metrics_csv is not None and metrics_csv.exists():
        export_metrics_table(
            metrics_csv,
            output_dir / "wallclock_speedup.tex",
            caption="Wall-clock performance and scaling statistics for GMM Parareal sampling.",
            label="tab:wallclock_speedup",
        )

    serial_dir = latest_run_dir("gmm2d_fm", "serial")
    parareal_dir = latest_run_dir("gmm2d_fm", "parareal")
    if serial_dir is not None and parareal_dir is not None:
        serial_summary = _load_summary(serial_dir / "summary.json")
        parareal_summary = _load_summary(parareal_dir / "summary.json")
        quality_rows = [
            {
                "method": "Serial",
                "sample_mmd_rbf": f"{serial_summary.get('sample_mmd_rbf', 0.0):.6f}",
                "convergence_error": "0.000000",
                "iterations_completed": "0",
                "converged": "True",
            },
            {
                "method": "Parareal",
                "sample_mmd_rbf": f"{parareal_summary.get('sample_mmd_rbf', 0.0):.6f}",
                "convergence_error": f"{parareal_summary.get('convergence_error', 0.0):.6f}",
                "iterations_completed": str(parareal_summary.get("iterations_completed", 0)),
                "converged": str(parareal_summary.get("converged", False)),
            },
        ]
        quality_table = format_booktabs_table(
            quality_rows,
            columns=[
                ("method", "Method"),
                ("sample_mmd_rbf", "MMD"),
                ("convergence_error", "Conv. Error"),
                ("iterations_completed", "K"),
                ("converged", "Converged"),
            ],
            caption="Quality diagnostics for the latest GMM sampling runs.",
            label="tab:gmm_quality",
        )
        _write_text(output_dir / "gmm_quality.tex", quality_table)

    cifar_train_dir = latest_run_dir("cifar10_fm", "train")
    cifar_sampling_base = latest_run_dir("cifar10_fm", "sampling")
    report_sampling_dirs = [
        Path("storage/runs/cifar10_fm/sampling/report_sampling"),
        Path("storage/runs/cifar10_fm/sampling/report_sampling_mpi2"),
        Path("storage/runs/cifar10_fm/sampling/report_sampling_mpi4"),
        Path("storage/runs/cifar10_fm/sampling/report_sampling_mpi7"),
    ]
    available_sampling_dirs = [path for path in report_sampling_dirs if path.exists()]
    if not available_sampling_dirs and cifar_sampling_base is not None:
        available_sampling_dirs = [cifar_sampling_base]
    if cifar_train_dir is not None and available_sampling_dirs:
        train_summary = _load_summary(cifar_train_dir / "summary.json")
        cifar_rows = []
        for sampling_dir in available_sampling_dirs:
            sampling_summary = _load_summary(sampling_dir / "summary.json")
            serial_time = float(sampling_summary.get("serial_time", 0.0))
            parareal_time = float(sampling_summary.get("parareal_time", 0.0))
            directory_name = sampling_dir.name
            if directory_name == "report_sampling":
                world_size = "1"
            elif directory_name == "report_sampling_mpi2":
                world_size = "2"
            elif directory_name == "report_sampling_mpi4":
                world_size = "4"
            elif directory_name == "report_sampling_mpi7":
                world_size = "7"
            else:
                world_size = "N/A"
            cifar_rows.append(
                {
                    "world_size": world_size,
                    "train_loss": f"{float(train_summary.get('final_mean_loss', 0.0)):.6f}",
                    "serial_time": f"{serial_time:.4f}",
                    "parareal_time": f"{parareal_time:.4f}",
                    "serial_over_parareal": _format_ratio(serial_time, parareal_time),
                    "iterations_completed": str(sampling_summary.get("iterations_completed", "N/A")),
                    "converged": str(sampling_summary.get("converged", "N/A")),
                }
            )
        cifar_table = format_booktabs_table(
            cifar_rows,
            columns=[
                ("world_size", "World Size"),
                ("train_loss", "Train Loss"),
                ("serial_time", "Serial Time"),
                ("parareal_time", "Parareal Time"),
                ("serial_over_parareal", "Serial/Parareal"),
                ("iterations_completed", "K"),
                ("converged", "Converged"),
            ],
            caption="Pilot CIFAR-10 flow matching results on the compact UNet baseline under 1, 2, and 4 process sampling runs.",
            label="tab:cifar_pilot",
        )
        _write_text(output_dir / "cifar_pilot.tex", cifar_table)

    print(f"LaTeX tables written to: {output_dir}")


if __name__ == "__main__":
    main()