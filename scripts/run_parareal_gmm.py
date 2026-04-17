from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import torch

from _common import choose_rank_gpu_map, configure_local_device, create_run_dir, gpu_status_payload, load_yaml_config
from _common import mpi_context_or_none, save_run_metadata, scheduler_for_runtime
from parareal_gen.benchmarks.metrics import rbf_mmd, scaling_efficiency, speedup_ratio
from parareal_gen.benchmarks.runner import BenchmarkRecord, save_benchmark_records
from parareal_gen.common.seed import seed_everything
from parareal_gen.common.timer import Timer
from parareal_gen.parareal import PararealSolver
from parareal_gen.parareal.convergence import trajectory_relative_error
from parareal_gen.solvers import CoarseOperator, FineOperator
from parareal_gen.solvers.coarse_operator import integrate_trajectory
from parareal_gen.utils.io import ensure_parent_dir, write_json
from run_serial_gmm import build_gmm_components


def _mode_name(mpi_context, requested_world_size: int) -> str:
    if mpi_context is not None and mpi_context.world_size > 1:
        return "parareal_mpi"
    if requested_world_size > 1:
        return "parareal_mp"
    return "parareal_serial"


def _write_iteration_errors(run_dir: Path, errors: list[float]) -> None:
    target = ensure_parent_dir(run_dir / "parareal_errors.csv")
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["iteration", "endpoint_relative_l2_error"])
        writer.writeheader()
        for index, error in enumerate(errors, start=1):
            writer.writerow({"iteration": index, "endpoint_relative_l2_error": error})


def run_parareal_experiment(
    model_config: dict[str, Any],
    solver_config: dict[str, Any],
    system_config: dict[str, Any],
    world_size_override: int | None = None,
    output_dir: str | Path | None = None,
    save_artifacts: bool = True,
) -> dict[str, Any] | None:
    experiment_config = model_config["experiment"]
    parareal_config = solver_config["solver"]
    benchmark_config = solver_config.get("benchmark", {})
    seed_everything(int(experiment_config["seed"]))

    mpi_context = mpi_context_or_none()
    current_rank = mpi_context.rank if mpi_context is not None else 0
    requested_world_size = mpi_context.world_size if mpi_context is not None else int(world_size_override or 1)
    rank_gpu_map = choose_rank_gpu_map(system_config, requested_world_size=requested_world_size)
    device = configure_local_device(rank_gpu_map, rank=current_rank)

    mixture, vector_field = build_gmm_components(model_config, device)
    coarse_operator = CoarseOperator(
        method=str(parareal_config["coarse_method"]),
        num_substeps=int(parareal_config["coarse_substeps"]),
    )
    fine_operator = FineOperator(
        method=str(parareal_config["fine_method"]),
        num_substeps=int(parareal_config["fine_substeps"]),
    )
    scheduler = scheduler_for_runtime(requested_world_size, rank_gpu_map, mpi_context)

    if mpi_context is not None and mpi_context.rank != 0:
        scheduler.worker_loop(vector_field, fine_operator)
        return None

    batch_size = int(experiment_config["batch_size"])
    num_reference_samples = int(experiment_config["num_reference_samples"])
    y_0 = torch.randn(batch_size, mixture.dim, device=device)

    serial_reference_steps = int(benchmark_config.get("serial_reference_steps", parareal_config["N"] * parareal_config["fine_substeps"]))
    reference_time_grid = torch.linspace(
        0.0,
        float(parareal_config["T"]),
        steps=serial_reference_steps + 1,
        device=device,
        dtype=y_0.dtype,
    )
    with Timer() as serial_timer:
        reference_trajectory = integrate_trajectory(
            vector_field,
            y_0,
            reference_time_grid,
            num_substeps=1,
            method=str(parareal_config["fine_method"]),
        )

    solver = PararealSolver(
        coarse_operator=coarse_operator,
        fine_operator=fine_operator,
        T=float(parareal_config["T"]),
        N=int(parareal_config["N"]),
        K=int(parareal_config["K"]),
        tol=float(parareal_config["tol"]),
        scheduler=scheduler,
    )
    try:
        with Timer() as timer:
            result = solver.solve(vector_field, y_0)
    finally:
        if hasattr(scheduler, "close"):
            scheduler.close()

    final_samples = result.final_trajectory[-1]
    reference_final = reference_trajectory[-1]
    convergence_error = trajectory_relative_error(reference_final, final_samples)
    reference_samples = mixture.sample(num_reference_samples, device=device)
    sample_mmd = rbf_mmd(reference_samples, final_samples)
    runtime_mode = _mode_name(mpi_context, requested_world_size)
    record = BenchmarkRecord(
        experiment=str(experiment_config["name"]),
        mode=runtime_mode,
        world_size=requested_world_size,
        repeat=0,
        wall_clock_time=timer.elapsed,
        serial_time=serial_timer.elapsed,
        speedup_ratio=speedup_ratio(serial_timer.elapsed, timer.elapsed),
        scaling_efficiency=scaling_efficiency(speedup_ratio(serial_timer.elapsed, timer.elapsed), requested_world_size),
        convergence_error=convergence_error,
        iterations_completed=result.iterations_completed,
        converged=result.converged,
    )
    summary = {
        "experiment": experiment_config["name"],
        "mode": runtime_mode,
        "device": str(device),
        "world_size": requested_world_size,
        "wall_clock_time": timer.elapsed,
        "serial_reference_time": serial_timer.elapsed,
        "speedup_ratio": record.speedup_ratio,
        "scaling_efficiency": record.scaling_efficiency,
        "convergence_error": convergence_error,
        "sample_mmd_rbf": sample_mmd,
        "iterations_completed": result.iterations_completed,
        "converged": result.converged,
        "gpu_status": gpu_status_payload(),
    }

    run_dir = Path(output_dir) if output_dir is not None else create_run_dir(experiment_config["name"], "parareal")
    run_dir.mkdir(parents=True, exist_ok=True)
    if save_artifacts:
        save_benchmark_records([record], run_dir)
        _write_iteration_errors(run_dir, result.errors)
        torch.save(final_samples.detach().cpu(), run_dir / "samples.pt")
        torch.save(reference_samples.detach().cpu(), run_dir / "reference_samples.pt")
        torch.save(reference_trajectory.detach().cpu(), run_dir / "reference_trajectory.pt")
        torch.save([iterate.detach().cpu() for iterate in result.iterates], run_dir / "parareal_iterates.pt")
        write_json(run_dir / "summary.json", summary)
    return {
        "run_dir": run_dir,
        "record": record,
        "summary": summary,
        "result": result,
        "reference_trajectory": reference_trajectory.detach().cpu(),
        "final_samples": final_samples.detach().cpu(),
        "reference_samples": reference_samples.detach().cpu(),
        "rank_gpu_map": rank_gpu_map,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Parareal on the analytic GMM flow matching benchmark.")
    parser.add_argument("--system", default="configs/system/single_gpu_debug.yaml", help="System config path.")
    parser.add_argument("--model", default="configs/model/gmm2d_fm.yaml", help="Model config path.")
    parser.add_argument("--solver", default="configs/solver/parareal_default.yaml", help="Parareal solver config path.")
    parser.add_argument("--world-size", type=int, default=None, help="Fallback world size when MPI is not active.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config = load_yaml_config(args.model)
    solver_config = load_yaml_config(args.solver)
    system_config = load_yaml_config(args.system)
    result = run_parareal_experiment(
        model_config=model_config,
        solver_config=solver_config,
        system_config=system_config,
        world_size_override=args.world_size,
        output_dir=args.output_dir,
    )
    if result is None:
        return
    save_run_metadata(
        result["run_dir"],
        args=vars(args),
        configs={
            "model": model_config,
            "solver": solver_config,
            "system": system_config,
        },
        world_size=int(result["summary"]["world_size"]),
        rank_gpu_map=result["rank_gpu_map"],
    )
    print(f"Parareal GMM run completed: {result['run_dir']}")


if __name__ == "__main__":
    main()