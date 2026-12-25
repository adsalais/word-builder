"""Climate and biome pictures: python biome_view.py data/world-42.npz ...

Writes an oblique view in biome colours next to each atlas, and one plate with
the biomes, rain and temperature of them all.
"""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import climate_zones as zones
from drainage_probe import YEAR
from engine_view import frame, lake_alpha
from landscape_probe import sheet
from offline_probe import color
from world_view import oblique, widths, PANEL


def texture(a):
    """Shaded biomes with rivers and lakes, north up."""
    z, sea, n = a["z"], a["sea"], a["z"].shape[1]
    size = frame(a)
    biome = np.where(a["biome"] == zones.ID["lake"], zones.ID["steppe"], a["biome"])
    rgb = zones.RGB[biome]
    # Bare rock shows through on steep ground.
    dy, dx = np.gradient(z, float(a["spacing"]))
    bare = np.clip((np.hypot(dx, dy) - 0.09) / 0.16, 0, 0.8)[..., None]
    bare = bare * (biome != zones.ID["ice"])[..., None]
    rgb = rgb * (1 - bare) + np.array([128, 116, 106]) * bare
    shade = 0.98 - 0.5 * (dx + dy) / np.sqrt(0.006 + dx * dx + dy * dy)
    # Sea ice is flat. The relief below it is the sea floor.
    shade = np.where(biome == zones.ID["sea_ice"], 1, shade)
    rgb = rgb * np.clip(shade, 0.5, 1.3)[..., None]
    water = color(
        z,
        [-1000, -400, -150, -50, 0],
        [(10, 35, 60), (19, 59, 86), (23, 88, 114), (40, 136, 149), (112, 191, 180)],
    )
    open_sea = sea & (biome != zones.ID["sea_ice"])
    rgb = np.where(open_sea[..., None], water, rgb)
    im = Image.fromarray(np.uint8(np.clip(rgb, 0, 255))[::-1])
    im = im.resize(size, Image.Resampling.BICUBIC)
    draw = ImageDraw.Draw(im)
    scale = size[0] / n
    for i, j in zip(*np.where(a["river"] & (a["q"] > 5 * YEAR) & (biome != zones.ID["ice"]))):
        step = int(a["step"][i, j])
        y = round(step / (n + 64))
        x = step - y * (n + 64)
        u, v = (j + 0.5) * scale, size[1] - (i + 0.5) * scale
        draw.line(
            (u, v, u + x * scale, v - y * scale),
            fill="#1f6a94",
            width=1 + int(min(3, np.sqrt(a["q"][i, j] / YEAR) / 12)),
        )
    for px, py, _ in a["oases"]:
        k = scale / float(a["spacing"])
        u, v = px * k, size[1] - py * k
        draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill="#1fa36b", outline="#0d3f33")
    im.paste((59, 164, 203), (0, 0, *size), lake_alpha(z, a["water"], size))
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas", nargs="+", type=Path)
    paths = p.parse_args().atlas
    width = max(1240, 30 + 30 * len(paths) + sum(widths(paths)))
    im, draw, label = sheet(width, 2370)
    x = 30
    label(30, 18, "Biomes, pluie, température", 32, bold=True)
    for path in paths:
        with np.load(path) as src:
            if "biome" not in src:
                p.error(f"{path} has no biomes, rebuild it with engine.py")
            a = {
                k: src[k]
                for k in "z sea lake river water q step spacing seed biome rain temperature oases".split()
            }
        base = texture(a)
        view = oblique(np.asarray(base), a["z"])
        view.save(path.with_name(path.stem + "-biomes-3d.png"))
        base.save(path.with_name(path.stem + "-biomes.png"))
        land_count = len(a["oases"])
        sea = a["sea"][..., None]
        rain = color(
            a["rain"],
            [0, 0.25, 0.7, 1.5, 3],
            [(226, 196, 140), (206, 206, 140), (110, 176, 130), (40, 120, 160), (40, 50, 130)],
        )
        warm = color(
            a["temperature"],
            [-10, 0, 10, 20, 28],
            [(235, 240, 250), (120, 170, 220), (120, 180, 120), (236, 196, 90), (200, 70, 50)],
        )
        w = widths([path])[0]
        label(x, 74, f"Monde {a['seed']}", 24, bold=True)
        land = ~a["sea"]
        rows = (
            (base, f"Biomes, {land_count} oasis"),
            (rain, f"Pluie, {a['rain'][land].min():.2f} à {a['rain'][land].max():.1f} m/an"),
            (
                warm,
                f"Température, {a['temperature'][land].min():.0f} à {a['temperature'][land].max():.0f} °C",
            ),
        )
        for r, (panel, title) in enumerate(rows):
            if not isinstance(panel, Image.Image):
                panel = np.where(sea, (16, 40, 62), panel)
                panel = Image.fromarray(np.uint8(panel)[::-1])
            y = 115 + r * (PANEL + 34)
            im.paste(panel.resize((w, PANEL), Image.Resampling.LANCZOS), (x, y))
            label(x, y + PANEL + 4, title, 18)
        x += w + 30
    for k, b in enumerate(zones.BIOMES[2:]):
        x, y = 30 + 240 * (k % 5), 2160 + 48 * (k // 5)
        draw.rectangle((x, y, x + 26, y + 26), fill=b.rgb)
        label(x + 34, y + 2, b.label, 16)
    im.save(paths[0].with_name("biomes.png"))


if __name__ == "__main__":
    main()
