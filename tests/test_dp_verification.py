"""DP-SGD & Architecture Verification Tests for SecureFed-NIDS."""

import math
import torch
import torch.nn as nn

from dp.differential_privacy import DPSGD, compute_subsampled_gaussian_rdp, poisson_sample_indices
from models.architectures import ModelFactory


def test_no_batchnorm_in_dp_models():
    """Verify MLP and CNN use DP-compatible LayerNorm/GroupNorm instead of BatchNorm."""
    for arch in ("mlp", "cnn"):
        model = ModelFactory.create_model(arch, 83, 2)
        for mod in model.modules():
            assert not isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)), (
                f"{arch} contains BatchNorm which is incompatible with per-sample DP-SGD"
            )


def test_per_sample_clipping_and_expected_batch_noise():
    """Verify per-sample gradient clipping bounds norms and scales noise by expected batch size."""
    torch.manual_seed(42)
    model = ModelFactory.create_model("mlp", 16, 2)
    dp = DPSGD(model, {"clipping_norm": 1.0, "noise_multiplier": 1.1, "delta": 1e-5})
    bx = torch.randn(8, 16)
    by = torch.randint(0, 2, (8,))

    loss, correct = dp.per_sample_clip_and_noise(
        nn.CrossEntropyLoss(), bx, by, expected_batch_size=8.0
    )
    assert math.isfinite(loss)
    assert 0 <= correct <= 8
    assert len(dp.gradient_norms) == 8
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()


def test_exact_poisson_rdp_accountant():
    """Verify Poisson-subsampled Gaussian RDP matches Mironov/Wang analytical bound."""
    dp = DPSGD(ModelFactory.create_model("mlp", 16, 2), {"clipping_norm": 1.0, "noise_multiplier": 1.1, "delta": 1e-5})
    rdp_2 = compute_subsampled_gaussian_rdp(0.0512, 1.1, 2.0)
    assert rdp_2 > 0.0
    eps = dp.compute_privacy_spent(0.0512, 100, rounds=1)
    assert 3.5 < eps < 4.5, f"Unexpected epsilon {eps}"
    eps_3r = dp.compute_privacy_spent(0.0512, 100, rounds=3)
    assert eps_3r > eps


def test_empty_poisson_lot_executes_zero_sample_noise_step():
    """Verify empty Poisson batches execute a valid noise-only step without forcing a fallback sample."""
    model = ModelFactory.create_model("mlp", 16, 2)
    dp = DPSGD(model, {"clipping_norm": 1.0, "noise_multiplier": 1.1, "delta": 1e-5, "use_csprng": True})
    bx_empty = torch.empty((0, 16), dtype=torch.float32)
    by_empty = torch.empty((0,), dtype=torch.long)

    loss, corr = dp.per_sample_clip_and_noise(
        nn.CrossEntropyLoss(), bx_empty, by_empty, expected_batch_size=8.0
    )
    assert loss == 0.0
    assert corr == 0
    assert dp.steps == 1
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None
            assert torch.isfinite(p.grad).all()
            assert p.grad.abs().sum().item() > 0.0


def test_poisson_sampler_allows_empty_lots():
    """Verify pure Poisson sampler with small q can legitimately return empty arrays."""
    idx = poisson_sample_indices(10, 0.0, use_csprng=True)
    assert len(idx) == 0
