"""Reproduce the overlap, transfer and conservation checks with a real atlas."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from hydro_levels import inherited, SIZES
from player_scene import SITES, Terrain
from regolith import sample


def contrast(a, center, step):
    def ratio(m, c):
        diff = np.abs(np.diff(m, axis=1))
        boundary = (np.arange(1, m.shape[1]) + c - m.shape[1] // 2) % step == 0
        return float(diff[:, boundary].mean() / max(1e-12, diff[:, ~boundary].mean()))

    return [ratio(a, center[0]), ratio(a.T, center[1])]


def probe(world, name):
    _, cx, cy, *_ = SITES[name]
    x = cx + np.arange(-43, 44) * 100
    y = cy + np.arange(-25, 26) * 100
    a = sample(world, x, y, name == "mer")
    b = sample(world, x[21:65], y[10:42], name == "mer")
    for k in a:
        np.testing.assert_array_equal(a[k][10:42, 21:65], b[k])
    report = dict(overlap_fields=len(a))
    if name not in ("joueur", "riviere"):
        return report
    with np.load(f"sol-{name}.npz") as full:
        for k in a:
            np.testing.assert_array_equal(a[k], full[k][487:538, 469:556])
        center = full["center_mm"] // 100
        report["edge_ratio"] = {
            k: {str(s): contrast(full[k], center, s // 100) for s in SIZES[:-1]}
            for k in ("regional_water", "regional_change", "z")
        }
        water = (
            full["rain_input"]
            + full["water_exchange"]
            - full["infiltrated"]
            - full["ponded"]
            - full["to_water"]
        )
        solids = full["z"] - full["pre_rain"] - full["sediment_exchange"]
        for field, error in [("water", water), ("sediment", solids)]:
            report[field + "_max_residual_m"] = float(np.max(abs(error)))
            assert report[field + "_max_residual_m"] < 1e-9
        report["max_inherited_water_m"] = float(full["regional_water"].max())
    return report


def regional_map(world, name):
    """Show the same 1024 m square after transport at 32, 8 and 2 metres."""
    _, cx, cy, *_ = SITES[name]
    image = Image.new("RGB", (3 * 522 + 10, 566), "#102536")
    draw = ImageDraw.Draw(image)
    for k, step in enumerate(SIZES[1:4], 1):
        axis = np.arange(-512000, 512000, step) + step // 2
        x, y = cx + axis, cy + axis
        a = inherited(world, x, y, level=k)
        wet = a["to_water"]
        water = a["runoff"]
        # One colour scale for cumulative movement across all three passes.
        scale = np.clip(np.log1p(40 * water) / np.log(41), 0, 1)[..., None]
        rgb = np.array([21, 46, 67]) + scale * np.array([55, 169, 159])
        rgb[wet > 0.003] = [245, 192, 113]
        tile = Image.fromarray(np.uint8(rgb[::-1])).resize((512, 512))
        start = 10 + (k - 1) * 522
        image.paste(tile, (start, 40))
        draw.text(
            (start, 12),
            f"{SIZES[k - 1] / 1000:g} m   |   cumul du ruissellement",
            fill="white",
        )
        draw.rectangle((start + 230, 270, start + 281, 321), outline="white")
    image.save(f"hydro-{name}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas")
    world = Terrain(p.parse_args().atlas)
    reports = {n: probe(world, n) for n in SITES}
    Path("hydro-controle.json").write_text(json.dumps(reports, indent=2))
    for n in ("joueur", "riviere"):
        regional_map(world, n)
