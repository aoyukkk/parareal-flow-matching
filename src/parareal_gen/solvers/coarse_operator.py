from __future__ import annotations

from dataclasses import dataclass

import torch

from .euler import euler_step
from .heun import heun_step


_STEPPERS = {
    "euler": euler_step,
    "heun": heun_step,
}


def integrate_interval(
    vector_field,
    y_start: torch.Tensor,
    t_start: float,
    t_end: float,
    num_substeps: int,
    method: str,
) -> torch.Tensor:
    if method not in _STEPPERS:
        raise ValueError(f"Unsupported solver method: {method}")
    if num_substeps <= 0:
        raise ValueError("num_substeps must be positive.")
    stepper = _STEPPERS[method]
    dt = (t_end - t_start) / float(num_substeps)
    y = y_start.clone()
    for step_index in range(num_substeps):
        t_value = torch.tensor(t_start + step_index * dt, device=y.device, dtype=y.dtype)
        y = stepper(vector_field, t_value, y, dt)
    return y


def integrate_trajectory(
    vector_field,
    y_0: torch.Tensor,
    time_grid: torch.Tensor,
    num_substeps: int,
    method: str,
) -> torch.Tensor:
    states = [y_0]
    current = y_0
    for t_start, t_end in zip(time_grid[:-1], time_grid[1:]):
        current = integrate_interval(
            vector_field=vector_field,
            y_start=current,
            t_start=float(t_start.item()),
            t_end=float(t_end.item()),
            num_substeps=num_substeps,
            method=method,
        )
        states.append(current)
    return torch.stack(states, dim=0)


@dataclass
class CoarseOperator:
    method: str = "euler"
    num_substeps: int = 1

    def __call__(self, vector_field, t_start: float, t_end: float, y_start: torch.Tensor) -> torch.Tensor:
        return integrate_interval(vector_field, y_start, t_start, t_end, self.num_substeps, self.method)