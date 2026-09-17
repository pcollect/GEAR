"""Training-only GEAR objective.

GEAR aligns a model's point representation with a local geometric relation,
filters conflicting auxiliary gradients point by point, and optionally learns
when to withdraw the auxiliary signal. It adds no inference-time parameters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _normal_bin(normal: Tensor) -> Tensor:
    length = torch.linalg.vector_norm(normal, dim=-1)
    octant = (
        (normal[..., 0] >= 0).long()
        + 2 * (normal[..., 1] >= 0).long()
        + 4 * (normal[..., 2] >= 0).long()
    )
    return torch.where(length > 0.25, octant, torch.full_like(octant, 8))


def _candidate_graph(
    xyz: Tensor,
    normal: Tensor,
    resolutions: Sequence[int],
    offsets: Sequence[int] = (-2, -1, 1, 2),
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Build a fixed-degree multi-scale graph by voxel sorting."""
    batch, points, _ = xyz.shape
    xyz_min = xyz.amin(dim=1, keepdim=True)
    extent = (xyz.amax(dim=1, keepdim=True) - xyz_min).clamp_min(1e-6)
    xyz_unit = (xyz - xyz_min) / extent
    positions = torch.arange(points, device=xyz.device)
    orientation = _normal_bin(normal)
    candidates = []
    validities = []
    scales = []

    for resolution_value in resolutions:
        resolution = int(resolution_value)
        if resolution <= 0:
            raise ValueError("resolutions must contain positive integers")
        voxel = torch.clamp((xyz_unit * resolution).long(), 0, resolution - 1)
        spatial_id = (
            voxel[..., 0]
            + resolution * voxel[..., 1]
            + resolution * resolution * voxel[..., 2]
        )
        cell_id = spatial_id * 9 + orientation
        resolution_candidates = [[] for _ in offsets]
        resolution_validities = [[] for _ in offsets]

        for batch_index in range(batch):
            order = torch.argsort(cell_id[batch_index], stable=True)
            ordered_cell = cell_id[batch_index].index_select(0, order)
            for offset_index, offset in enumerate(offsets):
                neighbor_position = positions + int(offset)
                in_range = (neighbor_position >= 0) & (neighbor_position < points)
                neighbor_position = neighbor_position.clamp(0, points - 1)
                neighbor = order.index_select(0, neighbor_position)
                valid = in_range & (
                    ordered_cell == ordered_cell.index_select(0, neighbor_position)
                )
                candidate = torch.empty_like(neighbor)
                candidate.scatter_(0, order, neighbor)
                original_valid = torch.empty_like(valid)
                original_valid.scatter_(0, order, valid)
                resolution_candidates[offset_index].append(candidate)
                resolution_validities[offset_index].append(original_valid)

        candidates.extend(resolution_candidates)
        validities.extend(resolution_validities)
        scales.extend([float(resolution)] * len(offsets))

    candidate = torch.stack(
        [torch.stack(slot, dim=0) for slot in candidates], dim=-1
    )
    valid = torch.stack(
        [torch.stack(slot, dim=0) for slot in validities], dim=-1
    )
    scale = xyz.new_tensor(scales).view(1, 1, -1)
    return xyz_unit, candidate, valid, scale


def _gather_points(feature: Tensor, indices: Tensor) -> Tensor:
    batch, points, candidates = indices.shape
    channels = feature.shape[-1]
    expanded = feature[:, :, None, :].expand(batch, points, candidates, channels)
    gather_index = indices[..., None].expand(batch, points, candidates, channels)
    return torch.gather(expanded, 1, gather_index)


def _optional_feature(
    value: Optional[Tensor], xyz: Tensor, channels: int, name: str
) -> Tensor:
    if value is None:
        return xyz.new_zeros((*xyz.shape[:2], channels))
    if value.shape != (*xyz.shape[:2], channels):
        raise ValueError(
            f"{name} must have shape {(*xyz.shape[:2], channels)}, got {value.shape}"
        )
    return value


@torch.no_grad()
def _geometry_relation_logits(
    xyz: Tensor,
    *,
    sdf: Optional[Tensor],
    normal: Optional[Tensor],
    flow: Optional[Tensor],
    condition: Optional[Tensor],
    resolutions: Sequence[int],
) -> Tuple[Tensor, Tensor, Tensor]:
    if xyz.ndim != 3 or xyz.shape[-1] != 3:
        raise ValueError(f"xyz must have shape [B, N, 3], got {xyz.shape}")
    sdf = _optional_feature(sdf, xyz, 1, "sdf")
    normal = _optional_feature(normal, xyz, 3, "normal")
    flow = _optional_feature(flow, xyz, 3, "flow")
    condition = _optional_feature(condition, xyz, 1, "condition")

    normal_length = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    normal_unit = normal / normal_length.clamp_min(1e-6)
    flow_length = torch.linalg.vector_norm(flow, dim=-1, keepdim=True)
    flow_unit = flow / flow_length.clamp_min(1e-6)
    xyz_unit, candidate, valid, scale = _candidate_graph(
        xyz, normal_unit, resolutions
    )

    candidate_xyz = _gather_points(xyz_unit, candidate)
    xyz_distance = (
        (xyz_unit[:, :, None, :] - candidate_xyz).square().sum(dim=-1)
        * scale.square()
    )

    candidate_normal = _gather_points(normal_unit, candidate)
    candidate_normal_length = _gather_points(normal_length, candidate)[..., 0]
    both_surface = (
        (normal_length[..., 0] > 0.25)[:, :, None]
        & (candidate_normal_length > 0.25)
    )
    normal_distance = 0.5 * (
        1.0
        - (normal_unit[:, :, None, :] * candidate_normal)
        .sum(dim=-1)
        .clamp(-1.0, 1.0)
    )
    normal_distance = torch.where(
        both_surface, normal_distance, torch.zeros_like(normal_distance)
    )

    sdf_normalized = sdf / sdf.std(dim=1, keepdim=True).clamp_min(1e-4)
    candidate_sdf = _gather_points(sdf_normalized, candidate)[..., 0]
    sdf_distance = 0.1 * (
        sdf_normalized[..., 0, None] - candidate_sdf
    ).square()

    candidate_flow = _gather_points(flow_unit, candidate)
    candidate_flow_length = _gather_points(flow_length, candidate)[..., 0]
    both_flow = (
        (flow_length[..., 0] > 0.25)[:, :, None]
        & (candidate_flow_length > 0.25)
    )
    flow_distance = 0.25 * (
        1.0
        - (flow_unit[:, :, None, :] * candidate_flow)
        .sum(dim=-1)
        .clamp(-1.0, 1.0)
    )
    flow_distance = torch.where(
        both_flow, flow_distance, torch.zeros_like(flow_distance)
    )

    condition_normalized = condition / condition.std(
        dim=1, keepdim=True
    ).clamp_min(1e-4)
    candidate_condition = _gather_points(condition_normalized, candidate)[..., 0]
    condition_distance = 0.1 * (
        condition_normalized[..., 0, None] - candidate_condition
    ).square()

    logits = -(
        xyz_distance
        + normal_distance
        + sdf_distance
        + flow_distance
        + condition_distance
    )
    return candidate, valid, logits.masked_fill(~valid, -1e4)


def geometry_relation_loss(
    hidden: Tensor,
    xyz: Tensor,
    *,
    sdf: Optional[Tensor] = None,
    normal: Optional[Tensor] = None,
    flow: Optional[Tensor] = None,
    condition: Optional[Tensor] = None,
    resolutions: Sequence[int] = (4, 8),
    hidden_temperature: float = 0.2,
) -> Tensor:
    """KL-align hidden affinities with condition-aware geometry affinities."""
    if hidden.shape[:2] != xyz.shape[:2] or hidden.ndim != 3:
        raise ValueError("hidden and xyz must share [batch, points] dimensions")
    if hidden_temperature <= 0:
        raise ValueError("hidden_temperature must be positive")
    candidate, valid, geometry_logits = _geometry_relation_logits(
        xyz,
        sdf=sdf,
        normal=normal,
        flow=flow,
        condition=condition,
        resolutions=resolutions,
    )
    target_probability = torch.softmax(geometry_logits, dim=-1)
    target_log_probability = torch.log_softmax(geometry_logits, dim=-1)

    hidden_normalized = F.normalize(hidden.float(), dim=-1, eps=1e-6)
    candidate_hidden = _gather_points(hidden_normalized, candidate)
    hidden_logits = (
        hidden_normalized[:, :, None, :] * candidate_hidden
    ).sum(dim=-1) / float(hidden_temperature)
    hidden_logits = hidden_logits.masked_fill(~valid, -1e4)
    hidden_log_probability = torch.log_softmax(hidden_logits, dim=-1)
    row_valid = valid.sum(dim=-1) >= 2
    row_kl = (
        target_probability * (target_log_probability - hidden_log_probability)
    ).sum(dim=-1)
    if not bool(row_valid.any()):
        return hidden.sum() * 0.0
    return row_kl[row_valid].mean()


def project_pointwise_gradient(
    task_gradient: Tensor,
    geometry_gradient: Tensor,
    target_ratio: float,
) -> Tuple[Tensor, dict]:
    """Remove pointwise conflicts and cap the geometry-gradient norm."""
    if task_gradient.shape != geometry_gradient.shape or task_gradient.ndim != 3:
        raise ValueError("gradients must have the same [B, N, C] shape")
    if target_ratio < 0:
        raise ValueError("target_ratio must be non-negative")
    task = task_gradient.detach().float()
    geometry = geometry_gradient.detach().float()
    point_dot = (task * geometry).sum(dim=-1, keepdim=True)
    task_norm_sq = task.square().sum(dim=-1, keepdim=True)
    conflict_coefficient = torch.minimum(
        point_dot, torch.zeros_like(point_dot)
    ) / task_norm_sq.clamp_min(1e-12)
    projected = geometry - conflict_coefficient * task

    task_norm = task.norm()
    geometry_norm = geometry.norm()
    projected_norm = projected.norm()
    denominator = (task_norm * geometry_norm).clamp_min(1e-12)
    cosine = (task * geometry).sum() / denominator
    finite = bool(
        torch.isfinite(task_norm)
        & torch.isfinite(geometry_norm)
        & torch.isfinite(projected_norm)
        & torch.isfinite(cosine)
    )
    if finite and bool(projected_norm > 0):
        scale = (
            float(target_ratio) * task_norm / projected_norm.clamp_min(1e-12)
        ).clamp(0.0, 1e6)
        projected = projected * scale
        effective_scale = float(scale.item())
    else:
        projected = torch.zeros_like(projected)
        effective_scale = 0.0
    stats = {
        "effective_scale": effective_scale,
        "gradient_cosine": float(cosine.item()) if finite else float("nan"),
        "compatible_fraction": float((point_dot >= 0).float().mean().item()),
    }
    return projected.to(dtype=task_gradient.dtype), stats


def parameter_gradient_cosine(
    first_loss: Tensor,
    second_loss: Tensor,
    parameters: Iterable[nn.Parameter],
) -> float:
    """Cosine between parameter gradients from two independent forwards."""
    parameters = tuple(parameter for parameter in parameters if parameter.requires_grad)
    first = torch.autograd.grad(first_loss, parameters, allow_unused=True)
    second = torch.autograd.grad(second_loss, parameters, allow_unused=True)
    dot = first_loss.new_zeros((), dtype=torch.float32)
    first_norm_sq = dot.clone()
    second_norm_sq = dot.clone()
    for first_gradient, second_gradient in zip(first, second):
        if first_gradient is None or second_gradient is None:
            continue
        first_float = first_gradient.detach().float()
        second_float = second_gradient.detach().float()
        dot = dot + (first_float * second_float).sum()
        first_norm_sq = first_norm_sq + first_float.square().sum()
        second_norm_sq = second_norm_sq + second_float.square().sum()
    cosine = dot / (first_norm_sq * second_norm_sq).sqrt().clamp_min(1e-12)
    return float(cosine.item()) if torch.isfinite(cosine) else 0.0


class MonotoneWithdrawalController:
    """Projected-SGD controller that can only reduce geometry survival."""

    def __init__(
        self,
        lr: float = 0.04,
        ema: float = 0.8,
        temperature: float = 0.01,
        device: Optional[torch.device] = None,
    ) -> None:
        if not 0.0 <= ema < 1.0:
            raise ValueError("ema must be in [0, 1)")
        if lr <= 0.0 or temperature <= 0.0:
            raise ValueError("lr and temperature must be positive")
        self.raw_survival = nn.Parameter(torch.tensor(1.0, device=device))
        self.optimizer = torch.optim.SGD([self.raw_survival], lr=float(lr))
        self.ema = float(ema)
        self.temperature = float(temperature)
        self.utility_ema: Optional[float] = None
        self.survival = 1.0

    def update(self, utility: float, enabled: bool = True) -> Tuple[float, float]:
        utility = float(utility)
        if self.utility_ema is None:
            self.utility_ema = utility
        else:
            self.utility_ema = (
                self.ema * self.utility_ema + (1.0 - self.ema) * utility
            )
        if enabled:
            self.optimizer.zero_grad(set_to_none=True)
            bounded = self.raw_survival + (
                self.raw_survival.clamp(0.0, 1.0) - self.raw_survival
            ).detach()
            normalized_utility = math.tanh(self.utility_ema / self.temperature)
            (-bounded * bounded.new_tensor(normalized_utility)).backward()
            self.optimizer.step()
            with torch.no_grad():
                self.raw_survival.clamp_(0.0, 1.0)
                self.survival = min(
                    self.survival, float(self.raw_survival.item())
                )
        return self.survival, self.utility_ema


@dataclass(frozen=True)
class GEARConfig:
    resolutions: Tuple[int, ...] = (4, 8)
    gradient_ratio: float = 0.1
    hidden_temperature: float = 0.2


class GEAR:
    """Small integration wrapper for the GEAR training objective."""

    def __init__(self, config: GEARConfig = GEARConfig()) -> None:
        if config.gradient_ratio < 0:
            raise ValueError("gradient_ratio must be non-negative")
        self.config = config

    def regularize(
        self,
        task_loss: Tensor,
        hidden: Tensor,
        xyz: Tensor,
        *,
        sdf: Optional[Tensor] = None,
        normal: Optional[Tensor] = None,
        flow: Optional[Tensor] = None,
        condition: Optional[Tensor] = None,
        survival: float = 1.0,
    ) -> Tuple[Tensor, Tensor, dict]:
        """Return a differentiable surrogate to add to the task loss."""
        geometry_loss = geometry_relation_loss(
            hidden,
            xyz,
            sdf=sdf,
            normal=normal,
            flow=flow,
            condition=condition,
            resolutions=self.config.resolutions,
            hidden_temperature=self.config.hidden_temperature,
        )
        task_gradient = torch.autograd.grad(
            task_loss, hidden, retain_graph=True
        )[0]
        geometry_gradient = torch.autograd.grad(
            geometry_loss, hidden, retain_graph=True
        )[0]
        projected, stats = project_pointwise_gradient(
            task_gradient,
            geometry_gradient,
            self.config.gradient_ratio * float(survival),
        )
        surrogate = (hidden * projected.detach()).sum()
        return surrogate, geometry_loss, stats

