from __future__ import annotations

from typing import Callable, Protocol, TypeAlias

import torch


Tensor: TypeAlias = torch.Tensor
VectorField: TypeAlias = Callable[[Tensor, Tensor], Tensor]


class TimeDependentModule(Protocol):
    def __call__(self, t: Tensor, y: Tensor) -> Tensor:
        ...