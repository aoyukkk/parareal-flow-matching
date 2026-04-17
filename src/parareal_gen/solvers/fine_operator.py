from __future__ import annotations

from dataclasses import dataclass

import torch

from .coarse_operator import integrate_interval


@dataclass
class FineOperator:
    method: str = "heun"
    num_substeps: int = 8

    def __call__(self, vector_field, t_start: float, t_end: float, y_start: torch.Tensor) -> torch.Tensor:
        return integrate_interval(vector_field, y_start, t_start, t_end, self.num_substeps, self.method)