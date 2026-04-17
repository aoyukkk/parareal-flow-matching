from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils

from _common import choose_rank_gpu_map, configure_local_device, create_run_dir, default_checkpoint_path, load_yaml_config
from _common import save_run_metadata
from parareal_gen.common.seed import seed_everything
from parareal_gen.models import CIFARVelocityUNet
from parareal_gen.models.flow_matching import flow_matching_loss
from parareal_gen.solvers.coarse_operator import integrate_trajectory
from parareal_gen.utils.io import write_csv, write_json


def _build_loader(config: dict, batch_size: int, num_workers: int) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    dataset = datasets.CIFAR10(
        root=str(Path(config["dataset"]["root"])),
        train=True,
        download=bool(config["dataset"].get("download", True)),
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_parameter, parameter in zip(ema_model.parameters(), model.parameters()):
            ema_parameter.mul_(decay).add_(parameter, alpha=1.0 - decay)
        for ema_buffer, model_buffer in zip(ema_model.buffers(), model.buffers()):
            ema_buffer.copy_(model_buffer)


def _sample_preview(model: torch.nn.Module, sample_batch_size: int, serial_steps: int, device: torch.device) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        y_0 = torch.randn(sample_batch_size, 3, 32, 32, device=device)
        time_grid = torch.linspace(0.0, 1.0, steps=serial_steps + 1, device=device, dtype=y_0.dtype)
        trajectory = integrate_trajectory(model, y_0, time_grid, num_substeps=1, method="heun")
    return trajectory[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a compact CIFAR-10 flow matching velocity model.")
    parser.add_argument("--config", default="configs/model/cifar10_fm.yaml", help="CIFAR-10 config path.")
    parser.add_argument("--system", default="configs/system/single_gpu_debug.yaml", help="System config path.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config(args.config)
    system_config = load_yaml_config(args.system)
    experiment_config = config["experiment"]
    model_config = config["model"]
    sampling_config = config["sampling"]

    seed_everything(int(experiment_config["seed"]))
    rank_gpu_map = choose_rank_gpu_map(system_config, requested_world_size=1)
    device = configure_local_device(rank_gpu_map)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = True

    run_dir = Path(args.output_dir) if args.output_dir is not None else create_run_dir(experiment_config["name"], "train")
    run_dir.mkdir(parents=True, exist_ok=True)

    loader = _build_loader(
        config,
        batch_size=int(experiment_config["batch_size"]),
        num_workers=int(experiment_config["num_workers"]),
    )
    model = CIFARVelocityUNet(
        in_channels=int(experiment_config["in_channels"]),
        base_channels=int(model_config["base_channels"]),
        time_embedding_dim=int(model_config["time_embedding_dim"]),
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(experiment_config["learning_rate"]),
        weight_decay=float(experiment_config["weight_decay"]),
    )

    history_rows = []
    global_step = 0
    for epoch in range(int(experiment_config["max_epochs"])):
        model.train()
        epoch_loss = 0.0
        for images, _ in loader:
            images = images.to(device, non_blocking=True)
            loss = flow_matching_loss(model, images)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=float(experiment_config["grad_clip_norm"]))
            optimizer.step()
            _update_ema(ema_model, model, decay=float(experiment_config["ema_decay"]))
            epoch_loss += loss.item()
            global_step += 1

        mean_epoch_loss = epoch_loss / max(len(loader), 1)
        history_rows.append(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "mean_loss": mean_epoch_loss,
            }
        )

    preview_samples = _sample_preview(
        ema_model,
        sample_batch_size=int(sampling_config["sample_batch_size"]),
        serial_steps=int(sampling_config["serial_steps"]),
        device=device,
    )
    checkpoint_path = default_checkpoint_path(str(experiment_config["checkpoint_name"]))
    checkpoint_payload = {
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "history": history_rows,
    }
    torch.save(checkpoint_payload, checkpoint_path)
    torch.save(checkpoint_payload, run_dir / str(experiment_config["checkpoint_name"]))
    utils.save_image((preview_samples.clamp(-1.0, 1.0) + 1.0) / 2.0, run_dir / "preview_samples.png", nrow=8)
    write_csv(run_dir / "training_history.csv", history_rows)
    write_json(
        run_dir / "summary.json",
        {
            "experiment": experiment_config["name"],
            "device": str(device),
            "checkpoint_path": str(checkpoint_path),
            "final_mean_loss": history_rows[-1]["mean_loss"] if history_rows else None,
        },
    )
    save_run_metadata(
        run_dir,
        args=vars(args),
        configs={
            "model": config,
            "system": system_config,
        },
        world_size=1,
        rank_gpu_map=rank_gpu_map,
    )
    print(f"CIFAR-10 training run completed: {run_dir}")


if __name__ == "__main__":
    main()