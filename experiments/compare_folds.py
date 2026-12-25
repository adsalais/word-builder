"""Render paired 512-cell northern profiles and process maps from engine exports."""

import argparse
import numpy as np
from PIL import Image
from landscape_probe import sheet, paint
from offline_probe import color


def relief(a):
    dry = dict(a, river=np.zeros_like(a["river"]))
    return paint(dry, int(a["spacing"]))


def profile(control, world, path):
    assert np.array_equal(control["initial"], world["initial"])
    assert int(world["spacing"]) == int(control["spacing"]) == 2000
    assert np.array_equal(control["history"][:, 0], world["history"][:, 0])
    im, draw, t = sheet(1450, 1030)
    t(32, 18, "Massif nord   /   Effet du plissement", 34, bold=True)
    t(
        32,
        77,
        f"Même relief de départ   •   Graine {world['seed']}   •   {int(world['history'][-1, 0]):,} ans de modèle   •   Coupe ouest-est à 785 km du bord sud".replace(
            ",", " "
        ),
        20,
    )
    low, high = 90, 320
    row = 392
    colors = ["#ffc271", "#66e4ee"]
    for i, a in enumerate((control, world)):
        x = 30 + i * 708
        t(
            x,
            126,
            ("Témoin sans plissement", "Compression et flexion de la croûte")[i],
            24,
            colors[i],
            True,
        )
        im.paste(relief(a).crop((low * 3, 42 * 3, high * 3, 182 * 3)), (x, 175))
        y = 175 + (469 - row) * 3 + 1
        for u in range(x, x + 690, 12):
            draw.line((u, y, u + 6, y), fill="white", width=2)
        r = a["z"][370:420, 150:230]
        p10, p90 = np.percentile(r, [10, 90])
        print("North 160x100 km", i, "p10 p90 spread max", p10, p90, p90 - p10, r.max())
        draw.rectangle((x + 180, 325, x + 419, 474), outline=colors[i], width=2)
        t(
            x,
            613,
            f"Dans le cadre, écart entre les 10ᵉ et 90ᵉ centiles    {p90 - p10:.0f} m",
            18,
            colors[i],
        )
    t(30, 675, "Altitude le long de la coupe en pointillés", 23, bold=True)
    lines = [a["z"][row, low:high] for a in (control, world)]
    peak = max(2000, 500 * np.ceil(np.max(lines) / 500))
    for height in np.arange(0, peak + 1, 500):
        y = 953 - 215 * height / peak
        draw.line((105, y, 1400, y), fill="#385160")
        t(15, y - 11, f"{height:.0f} m", 17)
    for i, line in enumerate(lines):
        draw.line(
            [
                (105 + 1295 * j / (high - low - 1), 953 - 215 * v / peak)
                for j, v in enumerate(line)
            ],
            fill=colors[i],
            width=3,
        )
    for j in range(5):
        t(91 + 316 * j, 971, f"{115 * j} km", 18)
    im.save(path)


def processes(a, path):
    im, d, t = sheet(1320, 828)
    t(25, 16, "Du sous-sol au littoral", 34, bold=True)
    t(
        26,
        74,
        "Stocks en fin de simulation et effets cumulés des processus géologiques",
        19,
    )
    for i, (key, title, unit, scale, tint) in enumerate(
        (
            ("aquifer", "Eau souterraine", "m d’eau", 1, (93, 212, 239)),
            ("baseflow", "Retour à la surface", "mm/an", 1000, (133, 236, 202)),
            ("exposure", "Exposition aux vagues", "indice", 1, (88, 191, 254)),
            ("folds", "Déformation verticale", "m", 1, None),
            ("lava", "Lave émise", "m", 1, (255, 119, 51)),
            ("wave_cut", "Érosion marine", "m", 1, (252, 216, 135)),
        )
    ):
        x = 25 + (i % 3) * 430
        y = 115 + (i // 3) * 350
        layer = a[key] * scale
        t(x, y, title, 21, bold=True)
        peak = max(1e-8, np.abs(layer).max())
        if tint:
            rgb = color(np.sqrt(layer / peak), [0, 1], [(32, 54, 67), tint])
            rgb[a["sea"] & (layer == 0)] = [9, 28, 47]
            note = f"0 à {peak:.2f} {unit}"
        else:
            rgb = color(
                layer / peak, [-1, 0, 1], [(63, 176, 242), (31, 48, 59), (255, 167, 73)]
            )
            note = f"Bleu −{peak:.0f} m   /   Orange +{peak:.0f} m"
        panel = Image.fromarray(np.uint8(rgb[::-1])).resize(
            (270, 270), Image.Resampling.LANCZOS
        )
        im.paste(panel, (x, y + 34))
        t(x, y + 308, note.replace(".", ","), 17)
    im.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("world")
    args = parser.parse_args()
    with np.load(args.control) as c, np.load(args.world) as a:
        profile(dict(c), dict(a), "massif-nord.png")
        processes(dict(a), "processus.png")
