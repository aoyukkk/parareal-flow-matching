from __future__ import annotations

import torch


def euler_step(vector_field, t: torch.Tensor, y: torch.Tensor, dt: float) -> torch.Tensor:
    return y + dt * vector_field(t, y)