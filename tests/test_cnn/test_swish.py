# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn.functional as F

from mmcv.cnn.bricks import Swish


def test_swish():
    act = Swish()
    input = torch.randn(1, 3, 64, 64)
    expected_output = input * F.sigmoid(input)
    output = act(input)
    # test output shape
    assert output.shape == expected_output.shape
    # test output value: the fused kernel rounds once instead of twice
    torch.testing.assert_close(output, expected_output)


def test_swish_grad():
    x = torch.randn(2, 3, 16, 16, dtype=torch.float64, requires_grad=True)
    torch.autograd.gradcheck(Swish(), (x, ))
    act = Swish()
    x = torch.randn(1, 3, 64, 64, requires_grad=True)
    grad_out = torch.randn_like(x)
    (grad, ) = torch.autograd.grad(act(x), x, grad_out)
    (expected, ) = torch.autograd.grad(x * F.sigmoid(x), x, grad_out)
    torch.testing.assert_close(grad, expected)
