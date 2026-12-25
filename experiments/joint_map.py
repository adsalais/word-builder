"""Plan sections through the fracture lattice, independent of topography."""

import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from joints import frame, plane, coords, damage


def render(seed, point):
    # Centre on the nearest crossing of the two widest families at datum.
    m = frame(seed)
    q = m @ point
    crossing = [
        plane(round(q[i] / pitch / 16) * 16, i, seed) for i, pitch in enumerate((10, 8))
    ]
    cx, cy = np.linalg.solve(m[:2, :2], crossing - m[:2, 2] * point[2])
    img = Image.new("RGB", (1250, 520), "#0d2132")
    d = ImageDraw.Draw(img)

    def label(x, y, s, size=21):
        d.text(
            (x, y), s, font=ImageFont.truetype("DejaVuSans.ttf", size), fill="#ebf2f6"
        )

    label(26, 16, "Un même croisement de diaclases   /   plans horizontaux", 29)
    colors = np.array(
        [[255, 181, 99], [66, 213, 183], [127, 172, 255], [217, 187, 255]]
    )
    for i, side in enumerate((640, 160, 40, 10)):
        a = (np.arange(288) - 143.5) * side / 288
        uv = coords(seed, cx + a[None, :], cy - a[:, None], point[2])
        rgb = np.full((288, 288, 3), [26.0, 53.0, 69.0])
        for k in reversed(range(i + 1)):
            # An inherited plane is drawn with its oldest colour. Fix line
            # thickness on screen to reveal the nested structure at each zoom.
            step = (16, 4, 1, 0.25)[k]
            mask = damage(seed, uv, step) ** (3 * 16 ** (i - k))
            rgb += mask[..., None] * (colors[k] - rgb)
        left = 26 + i * 306
        img.paste(Image.fromarray(rgb.astype("u1")), (left, 86))
        if i < 3:
            d.rectangle((left + 108, 194, left + 179, 265), outline="white", width=2)
        label(left, 392, f"{side} m de côté")
        d.rectangle((left, 436, left + 17, 453), fill=tuple(colors[i]))
        label(left + 28, 431, ("128–160 m", "32–40 m", "8–10 m", "2–2,5 m")[i], 19)
    label(
        26,
        480,
        "Couleurs par espacement nominal   ·   cadre blanc agrandi dans la vue suivante",
        17,
    )
    img.save("echelles.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    with np.load(args.scene) as a:
        render(args.seed, np.r_[a["center_mm"] * 0.001, a["datum"]])
