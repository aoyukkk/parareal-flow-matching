from __future__ import annotations

import statistics

import torch


def l2_error(reference: torch.Tensor, estimate: torch.Tensor) -> float:
    return torch.linalg.norm((reference - estimate).reshape(-1)).item()


def relative_l2_error(reference: torch.Tensor, estimate: torch.Tensor, eps: float = 1.0e-12) -> float:
    numerator = l2_error(reference, estimate)
    denominator = torch.linalg.norm(reference.reshape(-1)).item()
    return numerator / max(denominator, eps)


def speedup_ratio(serial_time: float, parallel_time: float) -> float:
    return serial_time / parallel_time if parallel_time > 0.0 else 0.0


def scaling_efficiency(speedup: float, world_size: int) -> float:
    return speedup / float(world_size) if world_size > 0 else 0.0


def mean_metric(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def rbf_mmd(
    reference: torch.Tensor,
    estimate: torch.Tensor,
    sigma: float | None = None,
    max_samples: int = 1024,
) -> float:
    if reference.shape[0] > max_samples:
        reference = reference[:max_samples]
    if estimate.shape[0] > max_samples:
        estimate = estimate[:max_samples]
    reference = reference.reshape(reference.shape[0], -1)
    estimate = estimate.reshape(estimate.shape[0], -1)
    with torch.no_grad():
        xx_sqdist = torch.cdist(reference, reference) ** 2
        yy_sqdist = torch.cdist(estimate, estimate) ** 2
        xy_sqdist = torch.cdist(reference, estimate) ** 2
        if sigma is None:
            sigma = torch.sqrt(torch.median(xy_sqdist + 1.0e-12)).item()
        gamma = 1.0 / max(2.0 * sigma * sigma, 1.0e-12)
        k_xx = torch.exp(-gamma * xx_sqdist)
        k_yy = torch.exp(-gamma * yy_sqdist)
        k_xy = torch.exp(-gamma * xy_sqdist)
        m = reference.shape[0]
        n = estimate.shape[0]
        if m > 1:
            term_xx = (k_xx.sum() - torch.diagonal(k_xx).sum()) / (m * (m - 1))
        else:
            term_xx = torch.tensor(0.0, device=reference.device, dtype=reference.dtype)
        if n > 1:
            term_yy = (k_yy.sum() - torch.diagonal(k_yy).sum()) / (n * (n - 1))
        else:
            term_yy = torch.tensor(0.0, device=estimate.device, dtype=estimate.dtype)
        term_xy = k_xy.mean()
        return max((term_xx + term_yy - 2.0 * term_xy).item(), 0.0)