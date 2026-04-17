from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def expand_time_like(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    view_shape = [t.shape[0]] + [1] * (x.ndim - 1)
    return t.view(*view_shape)


def sample_linear_bridge(x_1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_0 = torch.randn_like(x_1)
    t = torch.rand(x_1.shape[0], device=x_1.device, dtype=x_1.dtype)
    t_view = expand_time_like(t, x_1)
    x_t = (1.0 - t_view) * x_0 + t_view * x_1
    u_t = x_1 - x_0
    return x_0, t, x_t, u_t


def flow_matching_loss(model: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], x_1: torch.Tensor) -> torch.Tensor:
    _, t, x_t, u_t = sample_linear_bridge(x_1)
    prediction = model(t, x_t)
    return F.mse_loss(prediction, u_t)