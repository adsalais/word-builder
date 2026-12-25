"""Reproduce the seed 42 escarpment sections and closed local rock budgets."""

import argparse
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from terrain import Terrain
import scarps

# Cross-sections in world metres. Positive distance points uphill.
SECTIONS = [
    ("Rempart nord", 285000, 738902, 1),
    ("Cirque occidental", 179072, 490652, -1),
    ("Corniche du massif", 438500, 703334.5, 1),
]


def measure(d, z):
    steep = np.diff(z) > np.diff(d) * np.tan(np.deg2rad(55))
    ends = np.flatnonzero(np.diff(np.r_[False, steep, False])).reshape(-1, 2)
    if not len(ends):
        return 0, 0
    return max(ends, key=lambda p: z[p[1]] - z[p[0]])


def probe(world):
    img = Image.new("RGB", (1350, 580), "#101f2d")
    draw = ImageDraw.Draw(img)

    def label(x, y, text, n=20, color="#edf6fb"):
        draw.text(
            (x, y), text, fill=color, font=ImageFont.truetype("DejaVuSans.ttf", n)
        )

    label(27, 16, "Escarpements   /   coupes à l’échelle   ·   pas de 50 cm", 28)
    label(28, 65, "Sans recul", 19, "#a4b9cc")
    label(205, 65, "Après érosion et rupture", 19, "#69dec2")
    label(538, 65, "Pente continue supérieure à 55°", 19, "#ffbd6a")
    budget = []
    for i, (name, x, y, direction) in enumerate(SECTIONS):
        d = np.arange(-56, 88.1, 0.5)
        X = np.rint((x + direction * d) * 1000).astype(int)
        Y = [round(y * 1000)]
        before = world.sample(X, Y, 500, cliffs=False)["z"][0]
        after = world.sample(X, Y, 500)["z"][0]
        start, end = measure(d, after)
        height = float(after[end] - after[start])
        run = float(d[end] - d[start])
        a, b = measure(d, before)
        left = 26 + i * 444
        label(left, 110, name, 23)
        label(
            left,
            147,
            f"{height:.1f} m   ·   {np.degrees(np.arctan2(height, run)):.1f}°",
            21,
            "#ffbd6a",
        )
        low = min(before.min(), after.min())
        scale = min(2.78, 302 / (max(before.max(), after.max()) - low + 1))

        def curve(z, color, thickness, sl=slice(None)):
            pts = list(
                zip((left + scale * (d + 56))[sl], (498 - scale * (z - low))[sl])
            )
            if len(pts) > 1:
                draw.line(pts, fill=color, width=thickness)

        curve(before, "#a4b9cc", 3)
        curve(after, "#69dec2", 4)
        curve(after, "#ffbd6a", 6, slice(start, end + 1))
        draw.line((left, 527, left + scale * 25, 527), fill="white", width=3)
        label(left + scale * 25 + 9, 515, "25 m", 17)
        # Separate closed 1024 m square. Budget is before display filtering.
        axis = np.arange(-128, 128) * scarps.CELL
        g = scarps.grid(
            world, round(x / 4) * 4 + axis[None, :], round(y / 4) * 4 + axis[:, None]
        )
        volume = {k: float(v.sum() * scarps.CELL**2) for k, v in g.items()}
        assert abs(volume["failed"] - volume["talus"]) < 1e-5
        assert abs(volume["delta"] + volume["cut"]) < 1e-5
        budget.append(
            dict(
                section=name,
                x=x,
                y=y,
                direction=direction,
                continuous_rise_m=height,
                run_m=run,
                control_rise_m=float(before[b] - before[a]),
                closed_grid_m3=volume,
            )
        )
    img.save("coupes.png")
    Path("escarpements.json").write_text(
        json.dumps(budget, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas")
    probe(Terrain(p.parse_args().atlas))
