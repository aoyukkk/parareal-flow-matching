from __future__ import annotations

import copy
import multiprocessing as mp
from dataclasses import dataclass

import torch

from parareal_gen.common.device import resolve_torch_device


def _run_segment_task(payload):
    vector_field = payload["vector_field"]
    fine_operator = payload["fine_operator"]
    gpu_index = payload["gpu_index"]
    device = resolve_torch_device(gpu_index)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if hasattr(vector_field, "to"):
        vector_field = vector_field.to(device)
    y_start = payload["y_start_cpu"].to(device)
    y_end = fine_operator(vector_field, payload["t_start"], payload["t_end"], y_start)
    return payload["index"], y_end.detach().cpu()


@dataclass
class MultiprocessingSegmentScheduler:
    num_workers: int
    gpu_indices: list[int | None]

    def evaluate_segments(self, vector_field, fine_operator, time_grid: torch.Tensor, states: list[torch.Tensor]) -> list[torch.Tensor]:
        vector_field_payload = copy.deepcopy(vector_field).cpu() if hasattr(vector_field, "cpu") else vector_field
        tasks = []
        device = states[0].device
        for index, state in enumerate(states):
            tasks.append(
                {
                    "index": index,
                    "t_start": float(time_grid[index].item()),
                    "t_end": float(time_grid[index + 1].item()),
                    "y_start_cpu": state.detach().cpu(),
                    "vector_field": vector_field_payload,
                    "fine_operator": fine_operator,
                    "gpu_index": self.gpu_indices[index % len(self.gpu_indices)] if self.gpu_indices else None,
                }
            )
        if self.num_workers <= 1:
            return [fine_operator(vector_field, task["t_start"], task["t_end"], state) for task, state in zip(tasks, states)]
        context = mp.get_context("spawn")
        with context.Pool(processes=self.num_workers) as pool:
            outputs = pool.map(_run_segment_task, tasks)
        outputs = sorted(outputs, key=lambda item: item[0])
        return [value.to(device) for _, value in outputs]