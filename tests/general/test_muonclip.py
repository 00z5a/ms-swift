# Copyright (c) ModelScope Contributors. All rights reserved.
import torch

from swift.optimizers.muonclip import MuonClip


def _step(param, grad):
    param.grad = grad.clone()
    MuonClip([{'params': [param], 'apply_muon': True}], lr=1e-3).step()


def test_muonclip_conv_weight_matches_flattened_matrix():
    # A conv kernel (e.g. the Conv3d patch embedding of Qwen-VL models) must be updated like
    # the (out_channels, -1) matrix that Muon orthogonalizes.
    torch.manual_seed(0)
    shape = (16, 3, 2, 4, 4)
    weight, grad = torch.randn(shape), torch.randn(shape)

    conv = torch.nn.Parameter(weight.clone())
    _step(conv, grad)

    matrix = torch.nn.Parameter(weight.reshape(16, -1).clone())
    _step(matrix, grad.reshape(16, -1))

    torch.testing.assert_close(conv.detach(), matrix.detach().reshape(shape))
    assert not torch.equal(conv.detach(), weight)
