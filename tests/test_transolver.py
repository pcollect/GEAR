import torch

from models import Transolver


def test_transolver_shapes_and_hidden_observation():
    model = Transolver(
        feature_dim=4,
        output_dim=2,
        hidden_dim=32,
        layers=2,
        heads=4,
        slices=8,
    )
    xyz = torch.rand(2, 64, 3)
    features = torch.rand(2, 64, 4)
    output, hidden = model(xyz, features, return_hidden=True)
    assert output.shape == (2, 64, 2)
    assert hidden.shape == (2, 64, 32)

