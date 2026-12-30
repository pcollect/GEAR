from .transolver import Transolver

__all__ = ["Transolver", "configure_precision"]


def configure_precision():
    import torch

    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

