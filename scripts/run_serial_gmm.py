from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from _common import configure_local_device, create_run_dir, gpu_status_payload, load_yaml_config, save_run_metadata
from _common import choose_rank_gpu_map
from parareal_gen.benchmarks.metrics import rbf_mmd
from parareal_gen.benchmarks.runner import BenchmarkRecord, save_benchmark_records
from parareal_gen.common.seed import seed_everything
from parareal_gen.common.timer import Timer
from parareal_gen.models.gmm2d import GMMFlowMatchingVectorField, GaussianMixture2D
from parareal_gen.solvers.coarse_operator import integrate_trajectory
from parareal_gen.utils.io import write_json


def build_gmm_components(model_config: dict[str, Any], device: torch.device) -> tuple[GaussianMixture2D, GMMFlowMatchingVectorField]:
    gmm_config = model_config["gmm"]
    mixture = GaussianMixture2D(
        weights=torch.tensor(gmm_config["weights"], dtype=torch.float32),
        means=torch.tensor(gmm_config["means"], dtype=torch.float32),
        covariances=torch.tensor(gmm_config["covariances"], dtype=torch.float32),
    ).to(device)
    vector_field = GMMFlowMatchingVectorField(mixture).to(device)
    return mixture, vector_field


def run_serial_experiment(
    model_config: dict[str, Any],
    solver_config: dict[str, Any],
    system_config: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    experiment_config = model_config["experiment"]
    serial_solver_config = solver_config["solver"]
    seed_everything(int(experiment_config["seed"]))

    rank_gpu_map = choose_rank_gpu_map(system_config, requested_world_size=1)
    device = configure_local_device(rank_gpu_map)
    mixture, vector_field = build_gmm_components(model_config, device)

    batch_size = int(experiment_config["batch_size"])
    num_reference_samples = int(experiment_config["num_reference_samples"])
    T = float(serial_solver_config["T"])
    N = int(serial_solver_config["N"])
    method = str(serial_solver_config["method"])

    y_0 = torch.randn(batch_size, mixture.dim, device=device)
    time_grid = torch.linspace(0.0, T, steps=N + 1, device=device, dtype=y_0.dtype)
    with Timer() as timer:
        trajectory = integrate_trajectory(vector_field, y_0, time_grid, num_substeps=1, method=method)
    final_samples = trajectory[-1]
    reference_samples = mixture.sample(num_reference_samples, device=device)
    sample_mmd = rbf_mmd(reference_samples, final_samples)

    run_dir = Path(output_dir) if output_dir is not None else create_run_dir(experiment_config["name"], "serial")
    run_dir.mkdir(parents=True, exist_ok=True)
    record = BenchmarkRecord(
        experiment=str(experiment_config["name"]),
        mode="serial",
        world_size=1,
        repeat=0,
        wall_clock_time=timer.elapsed,
        serial_time=timer.elapsed,
        speedup_ratio=1.0,
        scaling_efficiency=1.0,
        convergence_error=0.0,
        iterations_completed=0,
        converged=True,
    )
    summary = {
        "experiment": experiment_config["name"],
        "mode": "serial",
        "device": str(device),
        "wall_clock_time": timer.elapsed,
        "method": method,
        "T": T,
        "N": N,
        "sample_mmd_rbf": sample_mmd,
        "gpu_status": gpu_status_payload(),
    }

    if save_artifacts:
        save_benchmark_records([record], run_dir)
        torch.save(final_samples.detach().cpu(), run_dir / "samples.pt")
        torch.save(reference_samples.detach().cpu(), run_dir / "reference_samples.pt")
        torch.save(trajectory.detach().cpu(), run_dir / "trajectory.pt")
        write_json(run_dir / "summary.json", summary)
    return {
        "run_dir": run_dir,
        "record": record,
        "rank_gpu_map": rank_gpu_map,
        "summary": summary,
        "final_samples": final_samples.detach().cpu(),
        "reference_samples": reference_samples.detach().cpu(),
        "trajectory": trajectory.detach().cpu(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the serial GMM flow matching baseline.")
    parser.add_argument("--config", default="configs/model/gmm2d_fm.yaml", help="Model config path.")
    parser.add_argument("--solver-config", default="configs/solver/serial_heun.yaml", help="Serial solver config path.")
    parser.add_argument("--system", default="configs/system/single_gpu_debug.yaml", help="System config path.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config = load_yaml_config(args.config)
    solver_config = load_yaml_config(args.solver_config)
    system_config = load_yaml_config(args.system)
    result = run_serial_experiment(model_config, solver_config, system_config, output_dir=args.output_dir)
    save_run_metadata(
        result["run_dir"],
        args=vars(args),
        configs={
            "model": model_config,
            "solver": solver_config,
            "system": system_config,
        },
        world_size=1,
        rank_gpu_map=result["rank_gpu_map"],
    )
    print(f"Serial GMM run completed: {result['run_dir']}")


if __name__ == "__main__":
    main()