import torch

from gear import (
    GEAR,
    GEARConfig,
    MonotoneWithdrawalController,
    geometry_relation_loss,
    project_pointwise_gradient,
)


def test_geometry_loss_is_finite_and_differentiable():
    torch.manual_seed(0)
    xyz = torch.rand(2, 64, 3)
    hidden = torch.rand(2, 64, 16, requires_grad=True)
    loss = geometry_relation_loss(hidden, xyz, resolutions=(2, 4))
    loss.backward()
    assert torch.isfinite(loss)
    assert hidden.grad is not None
    assert torch.isfinite(hidden.grad).all()


def test_projection_removes_pointwise_conflicts():
    task = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    geometry = torch.tensor([[[-1.0, 1.0], [1.0, -1.0]]])
    projected, _ = project_pointwise_gradient(task, geometry, target_ratio=0.1)
    assert torch.all((task * projected).sum(dim=-1) >= -1e-6)


def test_wrapper_backpropagates_to_model():
    torch.manual_seed(1)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 12), torch.nn.GELU(), torch.nn.Linear(12, 1)
    )
    xyz = torch.rand(2, 64, 3)
    hidden = model[1](model[0](xyz))
    output = model[2](hidden)
    task_loss = output.square().mean()
    gear = GEAR(GEARConfig(resolutions=(2, 4)))
    surrogate, geometry_loss, _ = gear.regularize(task_loss, hidden, xyz)
    (task_loss + surrogate).backward()
    assert torch.isfinite(geometry_loss)
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_withdrawal_is_monotone():
    controller = MonotoneWithdrawalController(lr=0.1, ema=0.0)
    values = [controller.update(-1.0)[0] for _ in range(3)]
    assert values == sorted(values, reverse=True)
    assert values[-1] < values[0]

