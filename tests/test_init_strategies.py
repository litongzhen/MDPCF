import numpy as np
import pytest
import torch

from mdpcf.sample import initialize_latent_candidates
from utils import get_args


def test_initialize_latent_candidates_strategies():
    center = torch.zeros(12, dtype=torch.float32)
    total_cfs = 8
    radius = 0.25
    device = torch.device("cpu")

    torch.manual_seed(42)
    dispersed = initialize_latent_candidates(center, total_cfs, radius, device, "dispersed")
    assert dispersed.shape == (total_cfs, 12)
    norms = torch.norm(dispersed - center.unsqueeze(0), dim=1)
    assert torch.allclose(norms, torch.full_like(norms, radius), atol=1e-5)

    identical = initialize_latent_candidates(center, total_cfs, radius, device, "identical")
    assert identical.shape == (total_cfs, 12)
    assert torch.allclose(identical, center.unsqueeze(0).repeat(total_cfs, 1))

    torch.manual_seed(42)
    gaussian = initialize_latent_candidates(center, total_cfs, radius, device, "gaussian_noise")
    assert gaussian.shape == (total_cfs, 12)
    assert torch.all(torch.isfinite(gaussian))

    torch.manual_seed(42)
    rand_unit = initialize_latent_candidates(center, total_cfs, radius, device, "random_unit")
    assert rand_unit.shape == (total_cfs, 12)
    ru_norms = torch.norm(rand_unit - center.unsqueeze(0), dim=1)
    assert torch.allclose(ru_norms, torch.full_like(ru_norms, radius), atol=1e-5)

    with pytest.raises(ValueError, match="Unknown latent_init_strategy"):
        initialize_latent_candidates(center, total_cfs, radius, device, "invalid_mode")


def test_identical_init_diversity_gradient_is_finite():
    center = torch.ones(8, dtype=torch.float32) * 0.5
    cands = initialize_latent_candidates(center, 6, 0.2, torch.device("cpu"), "identical")
    cands.requires_grad_(True)

    diffs = cands.unsqueeze(0) - cands.unsqueeze(1)
    triu_mask = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    sq_dists = (diffs[triu_mask] ** 2).sum(dim=-1)
    loss = -torch.sqrt(sq_dists + 1e-12).mean()
    loss.backward()

    assert torch.isfinite(loss)
    assert cands.grad is not None
    assert torch.all(torch.isfinite(cands.grad))


def test_cli_latent_init_strategy_parsing(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["main.py", "--dataname", "adult", "--latent_init_strategy", "random_unit"],
    )
    args = get_args()
    assert args.latent_init_strategy == "random_unit"
