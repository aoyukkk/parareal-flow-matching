from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from _bootstrap import PROJECT_ROOT
from parareal_gen.common.device import probe_gpus, resolve_torch_device
from parareal_gen.distributed import MPIFineScheduler, MultiprocessingSegmentScheduler, build_rank_gpu_map, get_mpi_context
from parareal_gen.utils.io import read_yaml, write_json
from parareal_gen.utils.paths import checkpoints_root, datasets_root, external_data_root, runs_root, storage_root


def resolve_repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    return read_yaml(resolve_repo_path(path))


def ensure_storage_layout() -> None:
    external_root = external_data_root()
    external_root.mkdir(parents=True, exist_ok=True)
    storage_root().mkdir(parents=True, exist_ok=True)
    for name in ("datasets", "checkpoints", "runs", "cache"):
        external_target = external_root / name
        external_target.mkdir(parents=True, exist_ok=True)
        virtual_target = storage_root() / name
        if virtual_target.exists() or virtual_target.is_symlink():
            continue
        try:
            virtual_target.symlink_to(external_target, target_is_directory=True)
        except OSError:
            virtual_target.mkdir(parents=True, exist_ok=True)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def create_run_dir(experiment: str, mode: str, suffix: str | None = None) -> Path:
    ensure_storage_layout()
    name = timestamp() if suffix is None else f"{timestamp()}_{suffix}"
    target = runs_root() / experiment / mode / name
    target.mkdir(parents=True, exist_ok=True)
    return target


def latest_run_dir(experiment: str, mode: str) -> Path | None:
    target = runs_root() / experiment / mode
    if not target.exists():
        return None
    candidates = [path for path in target.iterdir() if path.is_dir()]
    if not candidates:
        return None
    return sorted(candidates, key=lambda item: item.stat().st_mtime)[-1]


def choose_rank_gpu_map(system_config: dict[str, Any] | None, requested_world_size: int) -> dict[int, int | None]:
    runtime_config = (system_config or {}).get("runtime", {})
    avoid_gpu_indices = runtime_config.get("avoid_gpu_indices", [])
    busy_memory_threshold_mb = int(runtime_config.get("busy_memory_threshold_mb", 1024))
    return build_rank_gpu_map(
        requested_world_size,
        excluded_indices=avoid_gpu_indices,
        busy_memory_threshold_mb=busy_memory_threshold_mb,
    )


def assigned_gpu_indices(rank_gpu_map: dict[int, int | None]) -> list[int | None]:
    return [gpu_index for _, gpu_index in sorted(rank_gpu_map.items())]


def configure_local_device(rank_gpu_map: dict[int, int | None], rank: int = 0) -> torch.device:
    device = resolve_torch_device(rank_gpu_map.get(rank))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return device


def scheduler_for_runtime(
    requested_world_size: int,
    rank_gpu_map: dict[int, int | None],
    mpi_context,
):
    if mpi_context is not None and mpi_context.world_size > 1:
        return MPIFineScheduler(mpi_context=mpi_context, rank_gpu_map=rank_gpu_map)
    if requested_world_size > 1:
        return MultiprocessingSegmentScheduler(
            num_workers=requested_world_size,
            gpu_indices=assigned_gpu_indices(rank_gpu_map),
        )
    return None


def gpu_status_payload() -> list[dict[str, Any]]:
    payload = []
    for status in probe_gpus():
        payload.append(
            {
                "index": status.index,
                "name": status.name,
                "memory_total_mb": status.memory_total_mb,
                "memory_used_mb": status.memory_used_mb,
                "memory_free_mb": status.memory_free_mb,
                "utilization_gpu": status.utilization_gpu,
            }
        )
    return payload


def save_run_metadata(
    run_dir: str | Path,
    *,
    args: dict[str, Any],
    configs: dict[str, Any],
    world_size: int,
    rank_gpu_map: dict[int, int | None],
) -> None:
    payload = {
        "args": args,
        "configs": configs,
        "world_size": world_size,
        "rank_gpu_map": rank_gpu_map,
        "gpu_status": gpu_status_payload(),
    }
    write_json(Path(run_dir) / "run_metadata.json", payload)


def mpi_context_or_none():
    return get_mpi_context()


def default_checkpoint_path(checkpoint_name: str) -> Path:
    ensure_storage_layout()
    target = checkpoints_root() / checkpoint_name
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def default_dataset_root(relative_path: str | Path) -> Path:
    ensure_storage_layout()
    return resolve_repo_path(relative_path) if str(relative_path).startswith("/") else (PROJECT_ROOT / relative_path)