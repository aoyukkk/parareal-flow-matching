from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


def _as_tensor(data: list, *, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype)


@dataclass
class GaussianMixture2D:
    weights: torch.Tensor
    means: torch.Tensor
    covariances: torch.Tensor

    def __post_init__(self) -> None:
        self.weights = self.weights / self.weights.sum()
        self.num_components = int(self.weights.shape[0])
        self.dim = int(self.means.shape[-1])
        self._chol = torch.linalg.cholesky(self.covariances)

    def to(self, device: torch.device | str) -> "GaussianMixture2D":
        return GaussianMixture2D(
            weights=self.weights.to(device),
            means=self.means.to(device),
            covariances=self.covariances.to(device),
        )

    def sample(self, batch_size: int, device: torch.device | str | None = None) -> torch.Tensor:
        component_indices = torch.multinomial(self.weights, num_samples=batch_size, replacement=True)
        epsilon = torch.randn(batch_size, self.dim, device=self.weights.device)
        chol = self._chol[component_indices]
        samples = self.means[component_indices] + torch.einsum("bij,bj->bi", chol, epsilon)
        if device is not None:
            samples = samples.to(device)
        return samples

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        component_terms = []
        log_weights = torch.log(self.weights)
        constant = x.shape[-1] * torch.log(torch.tensor(2.0 * torch.pi, device=x.device, dtype=x.dtype))
        for index in range(self.num_components):
            delta = x - self.means[index]
            covariance = self.covariances[index]
            inv_covariance = torch.inverse(covariance)
            log_det = torch.logdet(covariance)
            mahalanobis = torch.einsum("bi,ij,bj->b", delta, inv_covariance, delta)
            component_terms.append(log_weights[index] - 0.5 * (mahalanobis + log_det + constant))
        return torch.logsumexp(torch.stack(component_terms, dim=0), dim=0)


class GMMFlowMatchingVectorField(nn.Module):
    def __init__(self, mixture: GaussianMixture2D):
        super().__init__()
        self.register_buffer("weights", mixture.weights)
        self.register_buffer("means", mixture.means)
        self.register_buffer("covariances", mixture.covariances)
        self.num_components = mixture.num_components
        self.dim = mixture.dim

    def _expand_time(self, t: torch.Tensor, batch_size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if t.ndim == 0:
            t = t.repeat(batch_size)
        if t.ndim == 1 and t.shape[0] == 1:
            t = t.repeat(batch_size)
        return t.to(device=device, dtype=dtype)

    def forward(self, t: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        batch_size = x_t.shape[0]
        t = self._expand_time(t, batch_size, x_t.dtype, x_t.device)
        identity = torch.eye(self.dim, dtype=x_t.dtype, device=x_t.device)
        velocities = []
        log_components = []
        log_weights = torch.log(self.weights.to(x_t.device, dtype=x_t.dtype))
        constant = self.dim * torch.log(torch.tensor(2.0 * torch.pi, device=x_t.device, dtype=x_t.dtype))
        for index in range(self.num_components):
            mean = self.means[index].to(x_t.device, dtype=x_t.dtype)
            covariance = self.covariances[index].to(x_t.device, dtype=x_t.dtype)
            mean_t = t[:, None] * mean[None, :]
            sigma_t = ((1.0 - t) ** 2)[:, None, None] * identity[None, :, :] + (t**2)[:, None, None] * covariance[None, :, :]
            delta = x_t - mean_t
            solved = torch.linalg.solve(sigma_t, delta[:, :, None]).squeeze(-1)
            operator = t[:, None, None] * covariance[None, :, :] - (1.0 - t)[:, None, None] * identity[None, :, :]
            component_velocity = mean[None, :] + torch.einsum("bij,bj->bi", operator, solved)
            mahalanobis = torch.einsum("bi,bi->b", delta, solved)
            sign, log_det = torch.linalg.slogdet(sigma_t)
            if not torch.all(sign > 0):
                raise ValueError("Encountered non-positive covariance in GMM flow field.")
            log_density = log_weights[index] - 0.5 * (mahalanobis + log_det + constant)
            velocities.append(component_velocity)
            log_components.append(log_density)

        stacked_log_components = torch.stack(log_components, dim=1)
        posterior = torch.softmax(stacked_log_components, dim=1)
        stacked_velocities = torch.stack(velocities, dim=1)
        return torch.sum(posterior[:, :, None] * stacked_velocities, dim=1)


def default_three_component_gmm(device: torch.device | str | None = None) -> GaussianMixture2D:
    mixture = GaussianMixture2D(
        weights=_as_tensor([0.34, 0.33, 0.33]),
        means=_as_tensor([[2.5, 0.0], [-2.0, 1.8], [-1.8, -2.2]]),
        covariances=_as_tensor(
            [
                [[0.50, 0.10], [0.10, 0.35]],
                [[0.35, -0.08], [-0.08, 0.45]],
                [[0.42, 0.05], [0.05, 0.55]],
            ]
        ),
    )
    if device is not None:
        return mixture.to(device)
    return mixture