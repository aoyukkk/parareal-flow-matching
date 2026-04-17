from __future__ import annotations

import torch

from parareal_gen.models.gmm2d import GMMFlowMatchingVectorField, default_three_component_gmm


def test_gmm_sampling_and_log_prob_are_finite() -> None:
    mixture = default_three_component_gmm()
    samples = mixture.sample(128)
    log_prob = mixture.log_prob(samples)
    assert samples.shape == (128, 2)
    assert torch.isfinite(log_prob).all()


def test_gmm_vector_field_shape_matches_samples() -> None:
    mixture = default_three_component_gmm()
    vector_field = GMMFlowMatchingVectorField(mixture)
    x_t = torch.randn(64, 2)
    t = torch.rand(64)
    velocity = vector_field(t, x_t)
    assert velocity.shape == x_t.shape
    assert torch.isfinite(velocity).all()