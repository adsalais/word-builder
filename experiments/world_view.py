"""Pictures of finished worlds: python world_view.py data/world-42.npz ...

Writes an oblique view next to each atlas, and one plate comparing them all.
"""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from drainage_probe import YEAR
from engine_view import frame, lake_alpha
from landscape_probe import paint, sheet

PANEL = 640  # Height of one map on the comparison plate.


def texture(a):
    """Shaded map, north up."""
    dry = np.zeros_like(a["lake"])
    base = paint(dict(a, lake=dry, river=dry), int(a["spacing"]))
    size = frame(a)
    base = base.resize(size)
    n = a["z"].shape[1]
    scale = size[0] / n
    draw = ImageDraw.Draw(base)
    for i, j in zip(*np.where(a["river"] & (a["q"] > 5 * YEAR))):
        step = int(a["step"][i, j])
        y = round(step / (n + 64))
        x = step - y * (n + 64)
        u, v = (j + 0.5) * scale, size[1] - (i + 0.5) * scale
        draw.line(
            (u, v, u + x * scale, v - y * scale),
            fill="#15577c",
            width=1 + int(min(3, np.sqrt(a["q"][i, j] / YEAR) / 12)),
        )
    base.paste(
        (59, 164, 203), (0, 0, *size), lake_alpha(a["z"], a["water"], size)
    )
    return base


def oblique(rgb, z, tilt=0.52, lift=0.012):
    """Parallel projection from the south. lift is pixels per metre, about 8 times true relief."""
    high, wide = rgb.shape[:2]
    z = np.asarray(
        Image.fromarray(np.maximum(z, 0)[::-1].astype("f")).resize(
            (wide, high), Image.Resampling.BICUBIC
        )
    )
    head = int(lift * z.max()) + 12
    height = head + int(high * tilt)
    out = np.full((height, wide, 3), (13, 34, 48), np.uint8)
    horizon = np.full(wide, height)
    cols = np.arange(wide)
    # March from the nearest row. Only what rises above the horizon is visible.
    for i in range(high - 1, -1, -1):
        top = np.clip((head + i * tilt - lift * z[i]).astype(int), 0, height)
        for k in range(int((horizon - top).max())):
            y = top + k
            hit = y < horizon
            out[y[hit], cols[hit]] = rgb[i, hit]
        horizon = np.minimum(horizon, top)
    return Image.fromarray(out)


def widths(paths):
    """Panel widths that keep the proportions of each map."""
    out = []
    for path in paths:
        with np.load(path) as a:
            rows, cols = a["sea"].shape
        out.append(round(PANEL * cols / rows))
    return out


def signed(v, limit):
    f = np.clip(abs(v) / limit, 0, 1)[..., None] ** 0.7
    rgb = (1 - f) * [34, 47, 63] + f * np.where(
        v[..., None] > 0, [255, 168, 75], [66, 196, 250]
    )
    return Image.fromarray(np.uint8(rgb[::-1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas", nargs="+", type=Path)
    paths = p.parse_args().atlas
    im, _, label = sheet(30 + 30 * len(paths) + sum(widths(paths)), 2140)
    x = 30
    label(30, 18, "Relief, isostasie, plis", 32, bold=True)
    for path in paths:
        with np.load(path) as src:
            a = {
                k: src[k]
                for k in "z sea lake river water q area step spacing seed isostasy folds".split()
            }
        base = texture(a)
        view = oblique(np.asarray(base), a["z"])
        view.save(path.with_name(path.stem + "-3d.png"))
        w = widths([path])[0]
        label(x, 74, f"Monde {a['seed']}", 24, bold=True)
        rows = (
            (base, f"Relief, sommet {a['z'].max():.0f} m"),
            (
                signed(a["isostasy"], 1000),
                f"Isostasie, {a['isostasy'].min():+.0f} à {a['isostasy'].max():+.0f} m",
            ),
            (
                signed(a["folds"], 2000),
                f"Plis, {a['folds'].min():+.0f} à {a['folds'].max():+.0f} m",
            ),
        )
        for r, (panel, title) in enumerate(rows):
            y = 115 + r * (PANEL + 34)
            im.paste(panel.resize((w, PANEL), Image.Resampling.LANCZOS), (x, y))
            label(x, y + PANEL + 4, title, 18)
        x += w + 30
    im.save(paths[0].with_name("worlds.png"))


if __name__ == "__main__":
    main()
