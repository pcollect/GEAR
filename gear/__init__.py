"""Minimal public interface for GEAR."""

from .core import (
    GEAR,
    GEARConfig,
    MonotoneWithdrawalController,
    geometry_relation_loss,
    parameter_gradient_cosine,
    project_pointwise_gradient,
)

__all__ = [
    "GEAR",
    "GEARConfig",
    "MonotoneWithdrawalController",
    "geometry_relation_loss",
    "parameter_gradient_cosine",
    "project_pointwise_gradient",
]

