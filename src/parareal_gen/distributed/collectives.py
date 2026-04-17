from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class SegmentTask:
    index: int
    t_start: float
    t_end: float
    y_start_numpy: np.ndarray


@dataclass
class SegmentResult:
    index: int
    y_end_numpy: np.ndarray


def to_segment_task(index: int, t_start: float, t_end: float, y_start: torch.Tensor) -> SegmentTask:
    return SegmentTask(
        index=index,
        t_start=t_start,
        t_end=t_end,
        y_start_numpy=y_start.detach().cpu().contiguous().numpy().copy(),
    )


def to_segment_result(index: int, y_end: torch.Tensor) -> SegmentResult:
    return SegmentResult(index=index, y_end_numpy=y_end.detach().cpu().contiguous().numpy().copy())