from __future__ import annotations

import argparse
from dataclasses import asdict

from _common import create_run_dir, load_yaml_config, save_run_metadata
from parareal_gen.benchmarks.runner import save_benchmark_records
from parareal_gen.benchmarks.scaling import aggregate_scaling
from parareal_gen.reporting.figures import plot_scaling_curves, plot_speedup_curve
from parareal_gen.utils.io import write_csv, write_json
from run_parareal_gmm import run_parareal_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a scaling study for GMM Parareal sampling.")
    parser.add_argument("--system", default="configs/system/single_gpu_debug.yaml", help="System config path.")
    parser.add_argument("--model", default="configs/model/gmm2d_fm.yaml", help="Model config path.")
    parser.add_argument("--solver", default="configs/solver/parareal_default.yaml", help="Parareal solver config path.")
    parser.add_argument("--repeats", type=int, default=None, help="Override the number of repeats.")
    parser.add_argument("--world-sizes", type=int, nargs="*", default=None, help="Override world sizes.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config = load_yaml_config(args.model)
    solver_config = load_yaml_config(args.solver)
    system_config = load_yaml_config(args.system)
    benchmark_config = solver_config.get("benchmark", {})

    world_sizes = args.world_sizes or benchmark_config.get("world_sizes", [1, 2, 4, 8])
    repeats = int(args.repeats or benchmark_config.get("repeats", 1))
    scaling_dir = create_run_dir(model_config["experiment"]["name"], "scaling") if args.output_dir is None else create_run_dir(model_config["experiment"]["name"], "scaling", suffix="manual")
    if args.output_dir is not None:
        from pathlib import Path

        scaling_dir = Path(args.output_dir)
        scaling_dir.mkdir(parents=True, exist_ok=True)

    records = []
    trial_dirs = []
    for world_size in world_sizes:
        for repeat in range(repeats):
            result = run_parareal_experiment(
                model_config=model_config,
                solver_config=solver_config,
                system_config=system_config,
                world_size_override=int(world_size),
                output_dir=scaling_dir / f"w{world_size}_r{repeat:02d}",
            )
            if result is None:
                raise RuntimeError("Scaling study does not support execution under active MPI workers.")
            record = result["record"]
            record.repeat = repeat
            records.append(record)
            trial_dirs.append(str(result["run_dir"]))

    save_benchmark_records(records, scaling_dir)
    aggregated = aggregate_scaling([asdict(record) for record in records])
    write_csv(scaling_dir / "aggregated_metrics.csv", aggregated)
    write_json(
        scaling_dir / "aggregated_metrics.json",
        {
            "records": aggregated,
            "trial_dirs": trial_dirs,
        },
    )
    plot_speedup_curve(scaling_dir / "aggregated_metrics.csv", scaling_dir / "speedup_curve.pdf")
    plot_scaling_curves(scaling_dir / "aggregated_metrics.csv", scaling_dir / "scaling_curves.pdf")
    save_run_metadata(
        scaling_dir,
        args=vars(args),
        configs={
            "model": model_config,
            "solver": solver_config,
            "system": system_config,
        },
        world_size=max(world_sizes) if world_sizes else 1,
        rank_gpu_map={},
    )
    print(f"Scaling study completed: {scaling_dir}")


if __name__ == "__main__":
    main()