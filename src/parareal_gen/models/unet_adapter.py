from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2
        exponent = -math.log(10000.0) / max(half_dim - 1, 1)
        frequencies = torch.exp(torch.arange(half_dim, device=t.device, dtype=t.dtype) * exponent)
        angles = t[:, None] * frequencies[None, :]
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if embedding.shape[-1] < self.embedding_dim:
            padding = self.embedding_dim - embedding.shape[-1]
            embedding = F.pad(embedding, (0, padding))
        return embedding


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int):
        super().__init__()
        groups_1 = min(8, in_channels)
        groups_2 = min(8, out_channels)
        self.norm1 = nn.GroupNorm(groups_1, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_channels)
        self.norm2 = nn.GroupNorm(groups_2, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor, time_embedding: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(time_embedding))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class CIFARVelocityUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 64,
        time_embedding_dim: int = 256,
    ) -> None:
        super().__init__()
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_embedding_dim),
            nn.Linear(time_embedding_dim, time_embedding_dim),
            nn.SiLU(),
            nn.Linear(time_embedding_dim, time_embedding_dim),
        )
        self.input_conv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.down_block_1 = ResidualBlock(base_channels, base_channels, time_embedding_dim)
        self.downsample_1 = nn.Conv2d(base_channels, base_channels, kernel_size=4, stride=2, padding=1)
        self.down_block_2 = ResidualBlock(base_channels, base_channels * 2, time_embedding_dim)
        self.downsample_2 = nn.Conv2d(base_channels * 2, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.mid_block = ResidualBlock(base_channels * 2, base_channels * 4, time_embedding_dim)
        self.up_1 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.up_block_1 = ResidualBlock(base_channels * 4, base_channels * 2, time_embedding_dim)
        self.up_2 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1)
        self.up_block_2 = ResidualBlock(base_channels * 2, base_channels, time_embedding_dim)
        self.output_norm = nn.GroupNorm(min(8, base_channels), base_channels)
        self.output_conv = nn.Conv2d(base_channels, in_channels, kernel_size=3, padding=1)

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t.repeat(x.shape[0])
        if t.ndim == 1 and t.shape[0] == 1:
            t = t.repeat(x.shape[0])
        time_embedding = self.time_embedding(t.to(dtype=x.dtype))

        h0 = self.input_conv(x)
        h1 = self.down_block_1(h0, time_embedding)
        h2 = self.down_block_2(self.downsample_1(h1), time_embedding)
        hm = self.mid_block(self.downsample_2(h2), time_embedding)
        hu1 = self.up_1(hm)
        hu1 = self.up_block_1(torch.cat([hu1, h2], dim=1), time_embedding)
        hu2 = self.up_2(hu1)
        hu2 = self.up_block_2(torch.cat([hu2, h1], dim=1), time_embedding)
        return self.output_conv(F.silu(self.output_norm(hu2)))