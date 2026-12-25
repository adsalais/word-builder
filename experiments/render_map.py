"""Plot the offline atlas measurements at their original 125 m spacing."""

from offline_probe import structure, relief, route, climate, trial, color, OUT
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(seed):
    a, b, k, _ = relief(seed, 512, structure(seed))
    z = a + b
    ocean, lake, idx, r, depth = route(z)
    _, flow = climate(z, ocean, lake)
    mask, q, *_ = trial(z, k, ocean, lake, idx, r, flow)
    draw_map(seed, z, ocean, lake, depth, mask, q, r, 512, 0, "world")


def draw_map(seed, z, ocean, lake, depth, mask, q, r, n, pad, prefix):
    dy, dx = np.gradient(z, 125)
    shade = (dy - dx) / np.sqrt(0.085 + dx * dx + dy * dy)
    levels = [0, 80, 240, 480, 750, 1100, 1500, 1750]
    palette = [
        (92, 151, 117),
        (125, 168, 113),
        (177, 191, 126),
        (217, 192, 132),
        (185, 137, 93),
        (155, 124, 111),
        (229, 219, 199),
        (253, 248, 241),
    ]
    if prefix == "mountain":
        levels = [0, 150, 400, 800, 1300, 1800, 2300, 3000]
    land = color(z, levels, palette)
    land *= np.clip(0.97 + 0.39 * shade, 0.51, 1.32)[:, :, None]
    water = color(
        z,
        [-1700, -750, -250, -60, 0],
        [(11, 35, 57), (17, 55, 83), (23, 81, 109), (39, 127, 148), (101, 189, 184)],
    )
    img = np.where(ocean[:, :, None], water, land)
    img[lake] = color(
        depth, [0, 70, 300], [(99, 196, 211), (52, 164, 203), (33, 128, 176)]
    )[lake]
    base = Image.fromarray(img[::-1].clip(0, 255).astype("uint8")).resize(
        (2048, 2048), Image.Resampling.BICUBIC
    )
    dr = ImageDraw.Draw(base)

    def xy(i):
        return (4 * (int(i) % n - pad) + 2, 2046 - 4 * (int(i) // n - pad))

    for i in np.flatnonzero(mask & (q[pad : pad + 512, pad : pad + 512] > 0)):
        i = (i // 512 + pad) * n + i % 512 + pad
        dr.line(
            [xy(i), xy(r[i])],
            fill="#12638a",
            width=3 + int(min(4, np.sqrt(q.flat[i] / 8e6))),
        )
    im = Image.new("RGB", (1024, 1136), "#0c2334")
    im.paste(base.resize((1024, 1024), Image.Resampling.LANCZOS))
    dr = ImageDraw.Draw(im)

    def label(x, y, t, size=18, bold=False):
        file = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        try:
            font = ImageFont.truetype(file, size)
        except OSError:
            font = ImageFont.load_default()
        dr.text((x, y), t, font=font, fill="#f0f3e8")

    dr.rounded_rectangle((23, 23, 249, 102), radius=8, fill="#0c2334")
    label(38, 33, "SEED  " + str(seed), 22, True)
    label(38, 66, "64 × 64 km    /    N ↑", 18)
    dr.rectangle((795, 957, 995, 1003), fill="#0c2334")
    dr.rectangle((807, 977, 935, 984), fill="white")
    dr.rectangle((871, 978, 934, 983), fill="#0c2334")
    label(945, 969, "8 km", 15)
    label(30, 1040, "Elevation (m)", 16, True)
    for i, (h, c) in enumerate(zip(levels, palette)):
        x = 30 + i * 75
        dr.rectangle((x, 1071, x + 74, 1085), fill=c)
        label(x, 1093, str(h), 15)
    for i, (name, c) in enumerate(
        [("Ocean", "#17516d"), ("Lake", "#53b5cf"), ("River", "#12638a")]
    ):
        x = 680 + i * 110
        dr.rectangle((x, 1071, x + 22, 1087), fill=c)
        label(x + 30, 1068, name, 16)
    im.save(OUT / f"{prefix}-{seed}.png")


if __name__ == "__main__":
    for s in (7, 42, 137):
        render(s)
