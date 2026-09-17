"""Minimal Transolver backbone for irregular point clouds."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class PhysicsAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        slices: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))
        self.project_x = nn.Linear(dim, dim)
        self.project_value = nn.Linear(dim, dim)
        self.project_slice = nn.Linear(self.head_dim, slices)
        nn.init.orthogonal_(self.project_slice.weight)
        self.to_q = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.to_k = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.to_v = nn.Linear(self.head_dim, self.head_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        batch, points, channels = x.shape
        values = self.project_value(x).reshape(
            batch, points, self.heads, self.head_dim
        ).permute(0, 2, 1, 3)
        projected = self.project_x(x).reshape(
            batch, points, self.heads, self.head_dim
        ).permute(0, 2, 1, 3)
        temperature = self.temperature.clamp(0.1, 5.0)
        slice_weights = torch.softmax(
            self.project_slice(projected) / temperature, dim=-1
        )
        slice_norm = slice_weights.sum(dim=2).clamp_min(1e-5)
        tokens = torch.einsum("bhnc,bhns->bhsc", values, slice_weights)
        tokens = tokens / slice_norm[..., None]

        query = self.to_q(tokens)
        key = self.to_k(tokens)
        value = self.to_v(tokens)
        attention = torch.softmax(
            torch.matmul(query, key.transpose(-1, -2)) * self.scale, dim=-1
        )
        tokens = torch.matmul(self.dropout(attention), value)
        output = torch.einsum("bhsc,bhns->bhnc", tokens, slice_weights)
        output = output.permute(0, 2, 1, 3).reshape(batch, points, channels)
        return self.to_out(output)


class TransolverBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        slices: int,
        mlp_ratio: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.attention = PhysicsAttention(hidden_dim, heads, slices, dropout)
        self.norm_mlp = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = hidden + self.attention(self.norm_attention(hidden))
        return hidden + self.mlp(self.norm_mlp(hidden))


class Transolver(nn.Module):
    """Transolver with a training-only observation point for GEAR."""

    def __init__(
        self,
        feature_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        layers: int = 8,
        heads: int = 8,
        slices: int = 32,
        mlp_ratio: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.config = {
            "feature_dim": int(feature_dim),
            "output_dim": int(output_dim),
            "hidden_dim": int(hidden_dim),
            "layers": int(layers),
            "heads": int(heads),
            "slices": int(slices),
            "mlp_ratio": int(mlp_ratio),
            "dropout": float(dropout),
        }
        self.preprocess = MLP(3 + feature_dim, hidden_dim * 2, hidden_dim)
        self.placeholder = nn.Parameter(torch.rand(hidden_dim) / hidden_dim)
        self.blocks = nn.ModuleList(
            [
                TransolverBlock(
                    hidden_dim, heads, slices, mlp_ratio, dropout
                )
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, output_dim)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        xyz: Tensor,
        features: Tensor | None = None,
        *,
        return_hidden: bool = False,
    ):
        if xyz.ndim != 3 or xyz.shape[-1] != 3:
            raise ValueError("xyz must have shape [batch, points, 3]")
        if features is None:
            features = xyz.new_empty((*xyz.shape[:2], 0))
        if features.shape[:2] != xyz.shape[:2]:
            raise ValueError("features and xyz must share batch and point dimensions")
        hidden = self.preprocess(torch.cat((xyz, features), dim=-1))
        hidden = hidden + self.placeholder[None, None, :]
        observation = hidden
        for block in self.blocks:
            hidden = block(hidden)
        output = self.head(self.norm(hidden))
        if return_hidden:
            return output, observation
        return output

