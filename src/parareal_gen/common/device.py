from __future__ import annotations

import csv
import os
import subprocess
from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class GPUStatus:
    index: int
    name: str
    memory_total_mb: int
    memory_used_mb: int
    utilization_gpu: int

    @property
    def memory_free_mb(self) -> int:
        return self.memory_total_mb - self.memory_used_mb

    @property
    def busy_score(self) -> tuple[int, int]:
        return (self.memory_used_mb, self.utilization_gpu)


def _run_nvidia_smi() -> list[GPUStatus]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    process = subprocess.run(command, check=True, capture_output=True, text=True)
    rows = csv.reader(process.stdout.strip().splitlines())
    statuses: list[GPUStatus] = []
    for row in rows:
        if not row:
            continue
        index, name, total, used, utilization = [item.strip() for item in row]
        statuses.append(
            GPUStatus(
                index=int(index),
                name=name,
                memory_total_mb=int(total),
                memory_used_mb=int(used),
                utilization_gpu=int(utilization),
            )
        )
    return statuses


def probe_gpus() -> list[GPUStatus]:
    try:
        return _run_nvidia_smi()
    except Exception:
        if not torch.cuda.is_available():
            return []
        statuses = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            total_mb = int(props.total_memory / 1024 / 1024)
            statuses.append(
                GPUStatus(
                    index=index,
                    name=props.name,
                    memory_total_mb=total_mb,
                    memory_used_mb=0,
                    utilization_gpu=0,
                )
            )
        return statuses


def _parse_visible_gpu_indices() -> list[int] | None:
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not value:
        return None
    parsed = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item.isdigit():
            parsed.append(int(item))
    return parsed or None


def visible_gpu_indices() -> list[int]:
    parsed = _parse_visible_gpu_indices()
    if parsed is None:
        return [status.index for status in probe_gpus()]
    return parsed


def map_physical_to_local_gpu_index(gpu_index: int) -> int:
    visible = _parse_visible_gpu_indices()
    if visible is None:
        return gpu_index
    if gpu_index not in visible:
        raise ValueError(f"GPU index {gpu_index} is not visible under CUDA_VISIBLE_DEVICES={visible}")
    return visible.index(gpu_index)


def select_idle_gpus(
    requested_count: int,
    excluded_indices: Iterable[int] | None = None,
    busy_memory_threshold_mb: int = 1024,
) -> list[int]:
    excluded = set(excluded_indices or [])
    visible = set(visible_gpu_indices())
    statuses = [status for status in probe_gpus() if status.index in visible and status.index not in excluded]
    if not statuses:
        return []
    preferred = [status for status in statuses if status.memory_used_mb <= busy_memory_threshold_mb]
    fallback = [status for status in statuses if status.memory_used_mb > busy_memory_threshold_mb]
    ordered = sorted(preferred, key=lambda item: item.busy_score) + sorted(
        fallback, key=lambda item: item.busy_score
    )
    return [status.index for status in ordered[:requested_count]]


def resolve_torch_device(gpu_index: int | None = None) -> torch.device:
    if torch.cuda.is_available() and gpu_index is not None:
        local_index = map_physical_to_local_gpu_index(gpu_index)
        return torch.device(f"cuda:{local_index}")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")