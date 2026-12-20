"""Check axial wraparound, cropping and ambiguity without relying on an estimator."""

import math

import pytest
import torch

from structfield import FieldMetadata, StructuralField
from structfield.experimental.texture import texture_alignment


def sample() -> StructuralField:
    prob = torch.zeros(2, 8, 3, 5)
    prob[:, 0] = 0.5
    prob[:, 7] = 0.5
    prob[0, :, 2, 4] = 0
    prob[0, 4, 2, 4] = 1
    scalar = torch.zeros(2, 1, 3, 5)
    coherence = scalar.clone()
    coherence[0] = 1
    return StructuralField(
        orientation_prob=prob,
        coherence=coherence,
        frequency_mean=scalar,
        frequency_var=scalar,
        structural_uncertainty=scalar,
        orientation_entropy=scalar,
        metadata=FieldMetadata(num_orientations=8, frequency_candidates=(0.1,)),
    )


def test_wrap_and_partial_tiles() -> None:
    result = texture_alignment(sample(), math.pi, tile_size=2)
    assert result.valid.shape == (2, 1, 2, 3)
    assert result.valid[0].all() and not result.valid[1].any()
    assert result.deviation[0, 0, 0, 0].item() == pytest.approx(math.pi / 16)
    assert result.deviation[0, 0, -1, -1].item() == pytest.approx(math.pi / 2)
    assert result.strength[0, 0, -1, -1].item() == pytest.approx(1)
    assert result.deviation[1].count_nonzero() == 0


def test_uniform_posterior_and_small_image() -> None:
    field = sample()
    field.orientation_prob.fill_(1 / 8)
    summary = texture_alignment(field, -math.pi)
    assert summary.valid.shape == (2, 1, 1, 1)
    assert not summary.valid.any()


def test_bad_settings() -> None:
    field = sample()
    with pytest.raises(ValueError):
        texture_alignment(field, math.nan)
    with pytest.raises(ValueError):
        texture_alignment(field, 0, tile_size=0)
    with pytest.raises(ValueError):
        texture_alignment(field, 0, min_strength=0)


def test_horizontal_roundoff_stays_in_half_open_interval() -> None:
    field = sample()
    field.orientation_prob.zero_()
    field.orientation_prob[:, 0] = 1.0
    field.orientation_prob[:, 7] = 1e-9
    summary = texture_alignment(field, 0.0)
    assert (summary.angle >= 0).all() and (summary.angle < math.pi).all()
    assert summary.deviation.max().item() < 1e-6
