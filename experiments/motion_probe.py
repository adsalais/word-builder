"""Paired section at a yielded basin, seed 42, 256 cells and 50 epochs."""

import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from terrain import Terrain
from refine import interpolate
import strata
from types import SimpleNamespace


def probe(path):
    yindex = 189
    w = Terrain(path)
    if w.h != 4000 or w.seed != 42 or "bed_motion" not in w.data:
        raise ValueError("use a 256 cell atlas with seed 42 and recorded bed motion")
    plain = SimpleNamespace(h=w.h, seed=w.seed, data=w.data.copy())
    plain.data.pop("bed_motion")
    x = np.linspace(90, 94, 1401)
    y = np.asarray(yindex)

    def at(k):
        return interpolate(w.data[k], x, y)

    top = at("z")
    roof = top - at("sediment")
    lo, hi = 760, 1120
    z = np.linspace(hi, lo, 721)[:, None]
    im = Image.new("RGB", (1620, 1200), "#10212c")
    d = ImageDraw.Draw(im)

    def text(x, y, t, size=24, color="#e1ecef", anchor="lt"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        d.text((x, y), t, font=font, fill=color, anchor=anchor)

    text(70, 36, "Déformation des dépôts d’un bassin lacustre", 40)
    text(
        70,
        103,
        f"Coupe ouest–est  /  Y = {4 * yindex + 2:.2f} km  /  grille de 4 km  /  altitudes en mètres  /  hauteur × 11,4",
        23,
        "#9dbcca",
    )
    colors = ["#37669a", "#4c98b2", "#75c3b0", "#efd78c", "#e48e61"]
    for i, c in enumerate(colors + ["#bcb9a6", "#465260"]):
        xx = 70 + i * 195
        d.rectangle((xx, 161, xx + 26, 185), fill=c)
        text(
            xx + 36,
            162,
            (
                f"{10 * i + 1}–{10 * i + 10}"
                if i < 5
                else ["Sol meuble", "Roches héritées"][i - 5]
            ),
            21,
        )
    # Actual intervals from the same material/provenance lookup used by terrain generation.
    for n, world in enumerate([plain, w]):
        pos = 262 + n * 452
        text(
            70,
            pos - 46,
            [
                "A   •   Interpolation sans déformation interne",
                "B   •   Inclinaison, flexion et décalage des couches",
            ][n],
            26,
        )
        epoch, _ = strata.provenance(world, (x + 0.5) * w.h, (y + 0.5) * w.h, z)
        rgb = np.array([list(bytes.fromhex(c[1:])) for c in colors])
        img = rgb[np.clip((epoch.astype(int) - 1) // 10, 0, 4)].astype(float)
        img[epoch % 2 == 0] *= 0.86
        img[epoch == 0] = [70, 82, 96]
        img[z > roof] = [188, 185, 166]
        img[z > top] = [28, 54, 69]
        if n == 0:
            old = epoch
        else:
            assert np.array_equal(old[:, ::350], epoch[:, ::350])
            change = abs(((epoch > 0).sum(0) - (old > 0).sum(0)) * 0.5)
            print(
                "Absolute base height change in metres (max, mean)",
                change.max(),
                change.mean(),
            )
        im.paste(
            Image.fromarray(img.astype("u1")).resize(
                (1401, 361), Image.Resampling.LANCZOS
            ),
            (120, pos),
        )
        for h in range(800, 1101, 50):
            text(104, pos + hi - h, str(h), 18, anchor="rm")
        for i in range(5):
            xx = 120 + i * 350
            for yy in range(pos, pos + 358, 12):
                d.line((xx, yy, xx, yy + 4), fill="#e8f4f4")
            text(xx, pos + 371, str(362 + i * 4), 20, anchor="mt")
        text(1575, pos + 371, "km", 19, anchor="mt")
    text(
        70,
        1145,
        "Couleurs par époque de dépôt, des plus anciennes aux plus récentes. Les pointillés indiquent les centres des cellules.",
        21,
    )
    im.save("deformation.png")


if __name__ == "__main__":
    probe(sys.argv[1])
