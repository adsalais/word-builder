"""Before and after pictures of joined windows: python tile_view.py site.npz ...

Reads files written by long_erosion.py with --tiles.
"""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from landscape_probe import sheet
from offline_probe import color
from long_erosion import CYCLE_YEARS

SIZE = 620


def relief(z, wet, r, top):
    rgb = color(
        z,
        [0, 0.12 * top, 0.4 * top, top],
        [(92, 146, 98), (134, 168, 104), (190, 172, 116), (232, 222, 204)],
    )
    dy, dx = np.gradient(z, r)
    shade = 0.85 - 0.8 * (dx + dy) / np.sqrt(0.02 + dx * dx + dy * dy)
    rgb = rgb * np.clip(shade, 0.4, 1.3)[..., None]
    return np.where(wet[..., None], (40, 110, 150), rgb)


def picture(rgb):
    image = Image.fromarray(np.uint8(np.clip(rgb, 0, 255))[::-1])
    return image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("tiles.png"))
    args = p.parse_args()
    im, _, label = sheet(30 + 3 * (SIZE + 30), 90 + len(args.site) * (SIZE + 75))
    label(30, 18, "Érosion locale / avant, après, différence", 32, bold=True)
    for row, path in enumerate(args.site):
        with np.load(path) as d:
            z0, z, wet, land = d["start"], d["z"], d["water"], d["land"]
            r = float(d["r"])
            river = d["channel"] if "channel" in d else d["river"] > 0
            years = int(d["cycles"]) * CYCLE_YEARS
            seed = int(d["seed"])
        top = max(60.0, np.percentile(z0, 99))
        before = relief(z0, wet | river, r, top)
        after = relief(z, ~land | river, r, top)
        dz = (z - z0)[..., None]
        f = np.clip(abs(dz) / 10, 0, 1) ** 0.7
        change = (1 - f) * (34, 47, 63) + f * np.where(
            dz > 0, (255, 190, 80), (70, 160, 250)
        )
        gained = (land & wet).sum() * r * r / 1e6
        titles = (
            f"Monde {seed}, {len(z) * r / 1000:.0f} km de côté",
            f"Après {years:,.0f} ans, {gained:.1f} km² gagnés sur l'eau".replace(
                ",", " ", 1
            ),
            "Orange déposé, bleu érodé, plein à 10 m",
        )
        for c, (rgb, title) in enumerate(zip((before, after, change), titles)):
            x, y = 30 + c * (SIZE + 30), 80 + row * (SIZE + 75)
            label(x, y, title, 20)
            im.paste(picture(rgb), (x, y + 32))
    im.save(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
