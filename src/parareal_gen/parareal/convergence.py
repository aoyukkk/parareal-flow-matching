from __future__ import annotations

import torch


def relative_l2_error(reference: torch.Tensor, estimate: torch.Tensor, eps: float = 1.0e-12) -> float:
    numerator = torch.linalg.norm((reference - estimate).reshape(-1)).item()
    denominator = torch.linalg.norm(reference.reshape(-1)).item()
    return numerator / max(denominator, eps)


def trajectory_relative_error(reference: torch.Tensor, estimate: torch.Tensor, eps: float = 1.0e-12) -> float:
    numerator = torch.linalg.norm((reference - estimate).reshape(-1)).item()
    denominator = torch.linalg.norm(reference.reshape(-1)).item()
    return numerator / max(denominator, eps)