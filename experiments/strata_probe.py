"""Generate two orthogonal vertical sections from a coupled world atlas."""

import sys
import zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from terrain import Terrain
from refine import interpolate
from materials import PROFILES
import strata


def probe(path):
    w = Terrain(path)
    a = w.data
    axis = (np.arange(w.n) + 0.5) * w.h
    r, _ = strata.column(w, axis, axis[:, None])(a["z"] - a["sediment"])
    print("Mismatch count at coarse centres", np.count_nonzero(r != a["lithology"]))
    with zipfile.ZipFile(path) as src:
        items = [
            i
            for i in src.infolist()
            if i.filename in ("volcanic_cap.npy", "strata_version.npy")
        ]
        print("Compressed payload", sum(i.compress_size for i in items))
    i, j = np.unravel_index(
        np.argmax(np.where(a["sea"], 0, a["cap_depth"])), a["z"].shape
    )
    cx, cy = axis[j], axis[i]
    offsets = np.arange(-640, 641) * 10
    sections = []
    for vertical in [False, True]:
        x, y = (cx, cy + offsets) if vertical else (cx + offsets, cy)
        z = w.sample(
            np.atleast_1d(x) * 1000,
            np.atleast_1d(y) * 1000,
            spacing=10000,
            channels=False,
        )["z"].ravel()
        cover = interpolate(a["sediment"], x / w.h - 0.5, y / w.h - 0.5)
        sections.append((strata.column(w, x, y), z, cover))
    top = int(np.ceil(max(s[1].max() for s in sections) / 100) * 100) + 50
    low = int(np.floor((min(s[1].min() for s in sections) - 450) / 100) * 100)
    z = np.linspace(top, low, 380)[:, None]
    im = Image.new("RGB", (1420, 1100), "#10212c")
    d = ImageDraw.Draw(im)

    def label(x, y, t, size=18):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        d.text((x, y), t, font=font, fill="#e1ecef")

    label(30, 18, "Stratigraphie   /   deux coupes au même point volcanique", 30)
    label(
        30,
        64,
        f"Centre  ({cx / 1000:g} km, {cy / 1000:g} km)     •     largeur 12,8 km     •     échelle verticale × {3800 / (top - low):.1f}     •     altitudes en mètres",
    )
    colors = np.array(
        [
            0xD78F7C,
            0x444564,
            0x9364A0,
            0xEEE7C2,
            0xDFB363,
            0xCB7941,
            0x538D7B,
            0x638BBE,
            0xB7BECC,
            0xE85242,
            0x87955C,
            0x92745F,
        ]
    )
    rgb = ((colors[:, None] >> [16, 8, 0]) & 255).astype("u1")
    np.testing.assert_allclose(
        sections[0][1][640], sections[1][1][640], atol=1e-8, rtol=0
    )
    for n, (column, surface, cover) in enumerate(sections):
        r, unit = column(z)
        if n == 0:
            intersection = (r[:, 640].copy(), unit[:, 640].copy())
        else:
            np.testing.assert_array_equal(r[:, 640], intersection[0])
            np.testing.assert_array_equal(unit[:, 640], intersection[1])
        out = rgb[np.where(r == 16, 11, r)]
        out[z > surface - cover] = rgb[10]
        out[z > surface] = [30, 55, 72]
        out[(z <= 0) & (z > surface)] = [55, 121, 153]
        y = 135 + n * 455
        im.paste(Image.fromarray(out), (97, y))
        label(97, y - 32, ["Ouest — Est", "Sud — Nord"][n], 21)
        for h in range(low, top + 1, 200):
            py = y + round((top - h) * 379 / (top - low))
            label(30, py - 10, str(h), 16)
            d.line((85, py, 96, py), fill="#91a6b0")
        for t in range(y, y + 380, 10):
            d.line((737, t, 737, t + 4), fill="white")
    for k, color in enumerate(rgb):
        x = 30 + (k % 6) * 227
        y = 1000 + (k // 6) * 37
        d.rectangle((x, y, x + 22, y + 22), fill=tuple(color))
        label(
            x + 31,
            y - 2,
            PROFILES[k].name
            if k < 10
            else ("Argilite" if k == 11 else "Dépôts meubles"),
        )
    im.save("coupes.png")


if __name__ == "__main__":
    probe(sys.argv[1])
