"""Regional alignment summaries for inspection of directional textures."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from structfield import StructuralField


@dataclass(frozen=True)
class TextureAlignment:
    """Tile maps [B,1,rows,cols]. Angles in radians are zero where valid is false."""

    angle: torch.Tensor
    strength: torch.Tensor
    deviation: torch.Tensor
    valid: torch.Tensor


def texture_alignment(
    field: StructuralField, reference_rad: float, *, tile_size: int = 32, min_strength: float = 0.1
) -> TextureAlignment:
    """Summarize alignment to a reference axis, retaining partial border tiles.

    Average the doubled-angle vectors of the full orientation posterior, weighted
    by local coherence, over all pixels in each tile. Strength is their resultant
    length per pixel, not a calibrated confidence or a defect probability.
    """
    if type(tile_size) is not int or tile_size < 1:
        raise ValueError("tile_size must be a positive integer")
    if not math.isfinite(reference_rad):
        raise ValueError("reference_rad must be finite")
    if not 0 < min_strength <= 1:
        raise ValueError("min_strength must be in (0, 1]")

    dtype = torch.float64 if field.dtype == torch.float64 else torch.float32
    prob = field.orientation_prob.to(dtype)
    angles = prob.new_tensor(field.metadata.orientation_bin_centers) * 2
    basis = torch.stack((angles.cos(), angles.sin()))
    vectors = torch.einsum("bkhw,dk->bdhw", prob, basis) * field.coherence
    kernel = tuple(min(size, tile_size) for size in field.spatial_shape)
    means = F.avg_pool2d(vectors, kernel, ceil_mode=True, count_include_pad=False)
    x, y = means.chunk(2, dim=1)
    strength = torch.hypot(x, y).clamp_max(1)
    valid = strength >= min_strength
    # Avoid atan2(0, 0) for flat tiles. Axes differing by pi are identical.
    angle = (0.5 * torch.atan2(y.where(valid, 0.0), x.where(valid, 1.0))).remainder(math.pi)
    # A tiny negative angle can round to exactly pi after the remainder.
    angle = angle.where(angle < math.pi, 0.0)
    delta = (angle - (reference_rad % math.pi)).abs()
    deviation = torch.minimum(delta, math.pi - delta)
    return TextureAlignment(angle, strength, deviation.where(valid, 0.0), valid)
