"""Atlas diagnostic and paired profile experiments. Run with an engine NPZ."""

import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import materials as m
from terrain import Terrain, geology
from scarps import evolve
import regolith


def trial(i):
    p = m.PROFILES[i]
    y, x = np.indices((132, 206)) * 4.0
    z = (
        420
        + 0.19 * x
        + 55 * np.tanh((x - 385 + 36 * np.sin(y / 70)) / 15)
        + 14 * np.cos(y / 58)
    )

    def rock(bed):
        h, j, _, _ = geology(x, y, bed, 0, 42)
        return m.structure(h, j, p.strength, p.joint)

    limit = np.tan(np.deg2rad(p.repose))
    result = evolve(z, np.full_like(z, 8.0), np.ones_like(z), rock, repose=limit)
    # Independent 10 cm weathering tray, with identical rainfall and slope.
    y, x = np.indices((90, 125)) * 0.1
    bed = 30 + 0.39 * x + 0.21 * np.sin(y * 3)
    h, j = rock(bed)
    blank = x * 0
    fields = dict(
        cover_fines=p.fines,
        talus_limit=limit,
        mat_fines=p.fines,
        glacial_cut=0,
        mat_frost=p.frost,
        mat_chemical=p.chemical,
    )
    soil = regolith.evolve(
        bed, h, j, blank + 1, blank, blank, blank, blank > 0, material=fields.get
    )
    np.testing.assert_allclose(soil["z"].sum(), bed.sum(), rtol=1e-12)
    np.testing.assert_allclose(result["failed"].sum(), result["talus"].sum(), atol=1e-8)
    return result, soil, j


def draw(path):
    a = Terrain(path).data
    canvas = Image.new("RGB", (1240, 1210), "#121e27")
    d = ImageDraw.Draw(canvas)

    def label(x, y, t, size=18, c="#dce8ee"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        d.text((x, y), t, fill=c, font=font)

    label(26, 20, "Géologie   /   substrat et couverture de surface", 29)
    colors = np.array(
        [
            0xD38C80,
            0x444564,
            0x9364A0,
            0xEEE7C2,
            0xDFB363,
            0xCB7941,
            0x538D7B,
            0x638BBE,
            0xB7BECC,
            0xE85242,
            0x8DB696,
            0xE2C272,
            0x9CCEF1,
            0xAC7256,
            0xC0AAC7,
            0x829884,
            0x92745F,
        ]
    )
    colors = (colors[:, None] >> [16, 8, 0]) & 255
    for k, key in enumerate(("lithology", "cover_type")):
        x = 26 + 604 * k
        label(x, 70, ["Roche dominante", "Couverture dominante ou roche à nu"][k], 21)
        rgb = colors[a[key]]
        rgb[a["sea"]] = [30, 55, 72]
        canvas.paste(
            Image.fromarray(rgb.astype("u1")).resize(
                (580, 580), Image.Resampling.NEAREST
            ),
            (x, 110),
        )
    for i, p in enumerate(m.PROFILES):
        x = 27 + 242 * (i % 5)
        y = 700 + 26 * (i // 5)
        d.rectangle((x, y + 3, x + 18, y + 21), fill=tuple(colors[i]))
        label(x + 28, y, p.name)
    label(
        26,
        818,
        "Même escarpement, dix roches   /   profondeur moyenne érodée en 13 cycles",
        23,
    )
    for i in range(10):
        r, s, j = trial(i)
        x = 26 + 240 * (i % 5)
        y = 865 + 163 * (i // 5)
        cut = r["cut"]
        label(x, y, f"{m.PROFILES[i].name}   {cut.mean():.1f} m", 17)
        print(
            m.PROFILES[i].name,
            "cut_m weathered_mm mean_joint",
            *(
                round(v, 4)
                for v in (cut.mean(), 1000 * s["weathered"].mean(), j.mean())
            ),
        )
        # Same scale for every panel, dark blue at zero, ochre at 104 m.
        t = np.clip(cut[..., None] / 104, 0, 1)
        canvas.paste(
            Image.fromarray(((1 - t) * [34, 64, 85] + t * [255, 197, 99]).astype("u1")),
            (x, y + 26),
        )
    label(
        26,
        1190,
        "Érosion cumulée hors effondrements   ·   bleu 0 m   /   ocre 104 m   ·   chaque panneau couvre 824 × 528 m",
        14,
    )
    canvas.save("materiaux.png")


if __name__ == "__main__":
    draw(sys.argv[1])
