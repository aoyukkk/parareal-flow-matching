from __future__ import annotations

from parareal_gen.common.device import GPUStatus
from parareal_gen.distributed import rank_gpu_map as rank_gpu_map_module


def test_rank_gpu_map_prefers_idle_devices(monkeypatch) -> None:
    statuses = [
        GPUStatus(index=0, name="GPU-0", memory_total_mb=24564, memory_used_mb=4000, utilization_gpu=60),
        GPUStatus(index=1, name="GPU-1", memory_total_mb=24564, memory_used_mb=0, utilization_gpu=0),
        GPUStatus(index=2, name="GPU-2", memory_total_mb=24564, memory_used_mb=0, utilization_gpu=0),
    ]
    monkeypatch.setattr(rank_gpu_map_module, "probe_gpus", lambda: statuses)
    monkeypatch.setattr(
        rank_gpu_map_module,
        "select_idle_gpus",
        lambda requested_count, excluded_indices=None, busy_memory_threshold_mb=1024: [1, 2][:requested_count],
    )
    mapping = rank_gpu_map_module.build_rank_gpu_map(world_size=3, excluded_indices=[], busy_memory_threshold_mb=1024)
    assert mapping == {0: 1, 1: 2, 2: 0}