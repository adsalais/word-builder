"""Measure the north-south slope discontinuity at the thin-ice atlas knot."""

import argparse
from pathlib import Path
import json
import numpy as np
from glacial_relief import surface
from refine import interpolate
from player_scene import SITES


def measure(atlas, scene):
    with np.load(scene) as a:
        center = a["center_mm"]
        if tuple(center) != SITES["eboulis"][1:3]:
            raise ValueError("use sol-eboulis.npz from the reference scene")
        z = a["z"][511:514, 600:910]
        ice = a["ice"][511:514, 600:910]
    with np.load(atlas) as a:
        h = int(a["spacing"])
        x = (center[0] + np.arange(88, 398)[None, :] * 100) / (1000 * h) - 0.5
        y = (center[1] + np.arange(-1, 2)[:, None] * 100) / (1000 * h) - 0.5
        if y[1, 0] % 1 != 0:
            raise ValueError("expected an atlas knot")

        def combined(fn):
            return sum(fn(a[k], x, y) for k in ("z", "ice"))

        def jump(b):
            # Median signed slope change isolates a coherent straight line
            # from positive and negative changes due to actual roughness.
            return float(np.median(np.diff(b, n=2, axis=0) / 0.1))

        np.testing.assert_allclose(ice, surface(a["ice"], x, y), atol=1e-10, rtol=0)
        return dict(
            samples=z.shape[1],
            atlas_bilinear=jump(combined(interpolate)),
            atlas_join=jump(combined(surface)),
            ice=jump(ice),
            final_surface=jump(z),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas")
    p.add_argument("scene")
    args = p.parse_args()
    Path("raccord-glace.json").write_text(
        json.dumps(measure(args.atlas, args.scene), indent=2)
    )
