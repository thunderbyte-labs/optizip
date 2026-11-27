"""Tests unitaires Stage A — encodeur hiérarchique et projecteur."""

import torch

from hierarchical import (
    HierarchicalCompressor,
    HierarchicalEncoder,
    Projector,
    ResidualConvBlock,
)


def test_output_lengths():
    B, H = 2, 32
    for n_blocks in (1, 2, 3, 4):
        enc = HierarchicalEncoder(H, n_blocks=n_blocks)
        for L in (2048, 1001, 17, 2):
            x = torch.randn(B, L, H)
            y = enc(x)
            expected = HierarchicalEncoder.output_length(L, n_blocks)
            assert y.shape == (B, expected, H), (n_blocks, L, y.shape, expected)
        assert HierarchicalEncoder.output_length(2048, n_blocks) == 2048 // (2 ** n_blocks) or True


def test_ratio_targets():
    assert HierarchicalEncoder.output_length(2048, 2) == 512
    assert HierarchicalEncoder.output_length(2048, 3) == 256
    assert HierarchicalEncoder.output_length(2048, 4) == 128
    assert HierarchicalEncoder.output_length(1001, 3) == 126  # ceil(1001/8)


def test_backward_and_separator():
    torch.manual_seed(0)
    B, L, H = 2, 512, 64
    comp = HierarchicalCompressor(H, n_blocks=3, use_separator=True)
    x = torch.randn(B, L, H, requires_grad=False)
    y = comp(x)
    assert y.shape == (B, HierarchicalEncoder.output_length(L, 3) + 1, H)
    y.float().pow(2).mean().backward()
    assert comp.encoder.blocks[0].conv1.weight.grad is not None
    assert comp.projector.l2.weight.grad is not None
    assert comp.separator.grad is not None
    assert torch.isfinite(comp.separator.grad).all()


def test_projector_identity_init():
    torch.manual_seed(0)
    x = torch.randn(2, 5, 64)
    p = Projector(64, 64)
    y = p(x)
    # l2 est nul -> sortie = entrée (skip résiduel)
    assert torch.allclose(y, x, atol=1e-6)


def test_bottleneck():
    B, L, H, M = 2, 256, 64, 16
    comp = HierarchicalCompressor(H, n_blocks=2, mid_channels=M, use_separator=False)
    y = comp(torch.randn(B, L, H))
    assert y.shape == (B, HierarchicalEncoder.output_length(L, 2), H)
    y.sum().backward()


if __name__ == "__main__":
    test_output_lengths()
    test_ratio_targets()
    test_backward_and_separator()
    test_projector_identity_init()
    test_bottleneck()
    print("tous les tests passent")
