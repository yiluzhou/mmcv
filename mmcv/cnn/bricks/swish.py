# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.registry import MODELS


@MODELS.register_module()
class Swish(nn.Module):
    """Swish Module.

    This module applies the swish function:

    .. math::
        Swish(x) = x * Sigmoid(x)

    This is the function PyTorch calls SiLU. It is computed with
    :func:`torch.nn.functional.silu`, one fused kernel that keeps only ``x``
    for the backward pass, instead of a sigmoid and a multiplication that
    keep both ``x`` and ``Sigmoid(x)``. The results agree to floating point
    rounding.

    Returns:
        Tensor: The output tensor.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)
