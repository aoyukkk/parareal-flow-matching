from __future__ import annotations

import torch


def heun_step(vector_field, t: torch.Tensor, y: torch.Tensor, dt: float) -> torch.Tensor:
    k_1 = vector_field(t, y)
    t_next = torch.as_tensor(t, device=y.device, dtype=y.dtype) + dt
    y_predict = y + dt * k_1
    k_2 = vector_field(t_next, y_predict)
    return y + 0.5 * dt * (k_1 + k_2)