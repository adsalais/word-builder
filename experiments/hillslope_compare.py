"""Matched terrain samples over 1.024 km squares at 2 m spacing."""

import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from player_scene import SITES
from terrain import Terrain


def compare(world):
    image = Image.new("RGB", (1040, 1110), "#101d27")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    for i, k in enumerate(("basalte", "crete")):
        label, x, y, *_ = SITES[k]
        axis = np.arange(-256, 256) * 2000
        for j, mode in enumerate(("avant", "après")):
            z = world.sample(x + axis, y + axis, 2000, hillslopes=bool(j))["z"]
            dy, dx = np.gradient(z, 2)
            light = (0.62 * dx - 0.60 * dy + 0.5) / np.sqrt(1 + dx**2 + dy**2)
            rgb = np.array([43, 59, 73]) + np.clip(light[..., None], 0, 1) * np.array(
                [206, 165, 116]
            )
            image.paste(
                Image.fromarray(rgb[::-1].astype("u1")), (5 + j * 519, 38 + i * 554)
            )
            draw.text((12 + j * 519, 7 + i * 554), label + "   /   " + mode, font=font)
            degrees = np.degrees(np.arctan(np.hypot(dx, dy)))
            print(
                k,
                mode,
                "slope degrees (median, p95, max)",
                np.percentile(degrees, [50, 95, 100]),
            )
    image.save("reliefs.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas")
    compare(Terrain(p.parse_args().atlas))
