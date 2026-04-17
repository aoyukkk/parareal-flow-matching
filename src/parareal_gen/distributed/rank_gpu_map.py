from __future__ import annotations

from typing import Iterable

from parareal_gen.common.device import probe_gpus, select_idle_gpus, visible_gpu_indices


def build_rank_gpu_map(
    world_size: int,
    excluded_indices: Iterable[int] | None = None,
    busy_memory_threshold_mb: int = 1024,
) -> dict[int, int | None]:
    visible = set(visible_gpu_indices())
    statuses = [status for status in probe_gpus() if status.index in visible]
    if not statuses:
        return {rank: None for rank in range(world_size)}
    preferred = select_idle_gpus(world_size, excluded_indices=excluded_indices, busy_memory_threshold_mb=busy_memory_threshold_mb)
    if len(preferred) < world_size:
        remaining = [status.index for status in statuses if status.index not in preferred and status.index not in set(excluded_indices or [])]
        preferred.extend(remaining)
    if not preferred:
        return {rank: None for rank in range(world_size)}
    return {rank: preferred[rank % len(preferred)] for rank in range(world_size)}