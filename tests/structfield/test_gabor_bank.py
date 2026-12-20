"""Independent scalar reference for the batched quadrature filter bank."""

import math

import pytest
import torch

from structfield.estimators.gabor import _gabor_kernels


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_frequency_major_kernel_order_and_normalization(dtype: torch.dtype) -> None:
    sigma, bins, frequencies = 1.5, 7, (0.07, 0.16)
    real, imag = _gabor_kernels(torch.empty(0, dtype=dtype), frequencies, bins, sigma, 1e-6)
    coords = torch.arange(-5, 6, dtype=dtype)
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    for index, (cosine, sine) in enumerate(zip(real[:, 0], imag[:, 0], strict=True)):
        angle = math.pi / 2 - index % bins * math.pi / bins
        u = x * math.cos(angle) + y * math.sin(angle)
        v = y * math.cos(angle) - x * math.sin(angle)
        window = torch.exp(-(u.square() + 0.5 * v.square()) / (2 * sigma**2))
        phase = (2 * math.pi * frequencies[index // bins]) * u
        for actual, expected in ((cosine, window * phase.cos()), (sine, window * phase.sin())):
            centered = expected - expected.mean()
            torch.testing.assert_close(actual, centered / centered.norm())
