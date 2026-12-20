"""Print CSV alignment measurements for a small image or a synthetic weave."""

import argparse
import csv
import math
import sys

import numpy as np
import torch
from PIL import Image

from structfield import AnalyticStructuralFieldEstimator
from structfield.experimental.texture import texture_alignment


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="grayscale/RGB image (default: synthetic stripes)")
    parser.add_argument("--reference-deg", type=float, default=0.0)
    parser.add_argument("--tile", type=int, default=32)
    args = parser.parse_args()
    if args.image:
        with Image.open(args.image) as source:
            image = torch.from_numpy(np.array(source.convert("L"), dtype=np.float32)) / 255
    else:
        y, x = torch.meshgrid(torch.arange(96), torch.arange(192), indexing="ij")
        image = 0.5 + 0.5 * torch.cos(torch.where(x < 96, y, x) * (2 * math.pi / 12))
    field = AnalyticStructuralFieldEstimator()(image[None, None])
    result = texture_alignment(field, math.radians(args.reference_deg), tile_size=args.tile)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("top_px", "left_px", "strength", "angle_deg", "deviation_deg"))
    for row, col in np.ndindex(result.valid.shape[-2:]):
        index = (0, 0, row, col)
        valid = bool(result.valid[index])
        writer.writerow(
            (
                row * args.tile,
                col * args.tile,
                float(result.strength[index]),
                math.degrees(result.angle[index]) if valid else "",
                math.degrees(result.deviation[index]) if valid else "",
            )
        )


if __name__ == "__main__":
    main()
