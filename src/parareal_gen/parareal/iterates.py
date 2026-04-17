from __future__ import annotations

import torch


def clone_trajectory(trajectory: torch.Tensor) -> torch.Tensor:
    return trajectory.clone()


def stack_iterates(iterates: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack(iterates, dim=0)