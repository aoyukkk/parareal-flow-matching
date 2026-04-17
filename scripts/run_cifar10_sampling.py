from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torchvision import utils

from _common import choose_rank_gpu_map, configure_local_device, create_run_dir, default_checkpoint_path, load_yaml_config
from _common import mpi_context_or_none, save_run_metadata, scheduler_for_runtime
from parareal_gen.common.seed import seed_everything
from parareal_gen.common.timer import Timer
from parareal_gen.models import CIFARVelocityUNet
from parareal_gen.parareal import PararealSolver
from parareal_gen.solvers import CoarseOperator, FineOperator
from parareal_gen.solvers.coarse_operator import integrate_trajectory
from parareal_gen.utils.io import write_json


def _safe_torch_load(path: Path, map_location: torch.device):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _build_model(config: dict[str, Any], checkpoint_path: Path, device: torch.device) -> CIFARVelocityUNet:
    model = CIFARVelocityUNet(
        in_channels=int(config["experiment"]["in_channels"]),
        base_channels=int(config["model"]["base_channels"]),
        time_embedding_dim=int(config["model"]["time_embedding_dim"]),
    ).to(device)
    checkpoint = _safe_torch_load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("ema_state_dict") or checkpoint.get("model_state_dict")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample CIFAR-10 images with serial or Parareal integration.")
    parser.add_argument("--config", default="configs/model/cifar10_fm.yaml", help="CIFAR-10 config path.")
    parser.add_argument("--solver", default="configs/solver/parareal_default.yaml", help="Parareal solver config path.")
    parser.add_argument("--system", default="configs/system/single_gpu_debug.yaml", help="System config path.")
    parser.add_argument("--checkpoint", default=None, help="Optional checkpoint path override.")
    parser.add_argument("--mode", choices=["serial", "parareal", "both"], default="both", help="Sampling mode.")
    parser.add_argument("--world-size", type=int, default=None, help="Fallback world size when MPI is not active.")
    parser.add_argument("--sample-batch-size", type=int, default=None, help="Optional sampling batch size override.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    solver_config = load_yaml_config(args.solver)
    system_config = load_yaml_config(args.system)
    experiment_config = config["experiment"]
    sampling_config = config["sampling"]
    parareal_config = solver_config["solver"]

    seed_everything(int(experiment_config["seed"]))
    mpi_context = mpi_context_or_none()
    current_rank = mpi_context.rank if mpi_context is not None else 0
    requested_world_size = mpi_context.world_size if mpi_context is not None else int(args.world_size or 1)
    rank_gpu_map = choose_rank_gpu_map(system_config, requested_world_size=requested_world_size)
    device = configure_local_device(rank_gpu_map, rank=current_rank)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint is not None else default_checkpoint_path(str(experiment_config["checkpoint_name"]))
    model = _build_model(config, checkpoint_path, device)
    scheduler = scheduler_for_runtime(requested_world_size, rank_gpu_map, mpi_context)
    fine_operator = FineOperator(method=str(parareal_config["fine_method"]), num_substeps=int(parareal_config["fine_substeps"]))

    if mpi_context is not None and mpi_context.rank != 0 and args.mode in {"parareal", "both"}:
        scheduler.worker_loop(model, fine_operator)
        return

    run_dir = Path(args.output_dir) if args.output_dir is not None else create_run_dir(experiment_config["name"], "sampling")
    run_dir.mkdir(parents=True, exist_ok=True)
    sample_batch_size = int(args.sample_batch_size or sampling_config["sample_batch_size"])
    y_0 = torch.randn(sample_batch_size, 3, 32, 32, device=device)
    summary: dict[str, Any] = {
        "experiment": experiment_config["name"],
        "device": str(device),
        "checkpoint_path": str(checkpoint_path),
        "sample_batch_size": sample_batch_size,
        "world_size": requested_world_size,
    }

    if args.mode in {"serial", "both"}:
        serial_steps = int(sampling_config["serial_steps"])
        serial_time_grid = torch.linspace(0.0, 1.0, steps=serial_steps + 1, device=device, dtype=y_0.dtype)
        with torch.no_grad():
            with Timer() as serial_timer:
                serial_trajectory = integrate_trajectory(model, y_0, serial_time_grid, num_substeps=1, method="heun")
        serial_samples = serial_trajectory[-1]
        torch.save(serial_samples.detach().cpu(), run_dir / "serial_samples.pt")
        utils.save_image((serial_samples.clamp(-1.0, 1.0) + 1.0) / 2.0, run_dir / "serial_samples.png", nrow=max(1, min(8, sample_batch_size)))
        summary["serial_time"] = serial_timer.elapsed

    if args.mode in {"parareal", "both"}:
        coarse_operator = CoarseOperator(
            method=str(parareal_config["coarse_method"]),
            num_substeps=int(parareal_config["coarse_substeps"]),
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
            with torch.no_grad():
                with Timer() as parareal_timer:
                    parareal_result = solver.solve(model, y_0)
        finally:
            if hasattr(scheduler, "close"):
                scheduler.close()
        parareal_samples = parareal_result.final_trajectory[-1]
        torch.save(parareal_samples.detach().cpu(), run_dir / "parareal_samples.pt")
        utils.save_image((parareal_samples.clamp(-1.0, 1.0) + 1.0) / 2.0, run_dir / "parareal_samples.png", nrow=max(1, min(8, sample_batch_size)))
        summary["parareal_time"] = parareal_timer.elapsed
        summary["iterations_completed"] = parareal_result.iterations_completed
        summary["converged"] = parareal_result.converged

    write_json(run_dir / "summary.json", summary)
    save_run_metadata(
        run_dir,
        args=vars(args),
        configs={
            "model": config,
            "solver": solver_config,
            "system": system_config,
        },
        world_size=requested_world_size,
        rank_gpu_map=rank_gpu_map,
    )
    print(f"CIFAR-10 sampling run completed: {run_dir}")


if __name__ == "__main__":
    main()