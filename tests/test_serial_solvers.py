from __future__ import annotations

import math

import torch

from parareal_gen.solvers.coarse_operator import integrate_trajectory
from parareal_gen.solvers.euler import euler_step
from parareal_gen.solvers.heun import heun_step


def _linear_decay(_, y: torch.Tensor) -> torch.Tensor:
    return -y


def test_heun_is_more_accurate_than_euler_for_linear_decay() -> None:
    y_0 = torch.tensor([1.0])
    dt = 0.25
    euler_value = euler_step(_linear_decay, torch.tensor(0.0), y_0, dt)
    heun_value = heun_step(_linear_decay, torch.tensor(0.0), y_0, dt)
    exact = torch.tensor([math.exp(-dt)])
    assert torch.abs(heun_value - exact).item() < torch.abs(euler_value - exact).item()


def test_integrate_trajectory_returns_expected_shape() -> None:
    y_0 = torch.randn(16, 2)
    time_grid = torch.linspace(0.0, 1.0, steps=9)
    trajectory = integrate_trajectory(_linear_decay, y_0, time_grid, num_substeps=1, method="heun")
    assert trajectory.shape == (9, 16, 2)