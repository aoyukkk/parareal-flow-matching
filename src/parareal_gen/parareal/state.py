from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class PararealResult:
    time_grid: torch.Tensor
    iterates: list[torch.Tensor] = field(default_factory=list)
    errors: list[float] = field(default_factory=list)
    converged: bool = False
    iterations_completed: int = 0

    @property
    def final_trajectory(self) -> torch.Tensor:
        return self.iterates[-1]