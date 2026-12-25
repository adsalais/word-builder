"""Plot final relief and signed net lowering. Run where the three NPZ files live."""

import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from long_view import shade, tile, CUT, NAMES


def span(z):
    return np.percentile(z, 95) - np.percentile(z, 5)


def render(site, a):
    dz = a["dz"][CUT]
    p, b = [a["deformed_" + k + "_frames"][-1][CUT] for k in ("passive", "active")]
    extra = p + dz - b
    up, ub = [a["uniform_" + k + "_frames"][-1][CUT] for k in ("passive", "active")]
    interaction = extra - (up + dz - ub)
    lo, hi = np.percentile([p, b], [1, 99])
    im = Image.new("RGB", (1500, 730), "#10212c")
    draw = ImageDraw.Draw(im)

    def label(x, y, t, size=23, c="#ecf1f3"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), t.replace(".", ","), font=font, fill=c, anchor="lt")

    label(45, 28, NAMES[site] + "   /   " + str(a["steps"][-1]) + " cycles", 36)
    label(
        45,
        83,
        "10,24 km de côté   •   maille de 80 m   •   nord en haut   •   même échelle d’altitude pour les deux reliefs",
        22,
    )
    for x, z, title in [(45, p, "Sans mouvement"), (525, b, "Avec mouvement")]:
        label(x, 137, title, 26)
        im.paste(tile(shade(z, lo, hi, a["r"])), (x, 180))
        label(x, 653, f"Relief P95 − P5    {span(z):.1f} m")
    label(1005, 137, "Effet sur l’érosion nette", 26)
    scale = np.clip(abs(extra) / 10, 0, 1)[..., None]
    rgb = (1 - scale) * [38, 53, 68] + scale * np.where(
        extra[..., None] > 0, [255, 159, 78], [65, 193, 248]
    )
    im.paste(tile(rgb), (1005, 180))
    label(1005, 653, "Plus de creusement", 20, "#ff9f4e")
    label(1225, 653, "Moins ou dépôt", 20, "#41c1f8")
    label(1005, 687, "Déplacement soustrait   •   saturation à ±10 m", 18)
    label(45, 687, f"Mouvement vertical de {dz.min():+.1f} à {dz.max():+.1f} m", 18)
    label(
        525, 687, f"Effet net absolu P90    {np.percentile(abs(extra), 90):.2f} m", 18
    )
    im.save(site + ".png")
    for mode in ("deformed", "uniform"):
        ref = a[mode + "_passive_removed"][CUT]
        for branch in ("passive", "active"):
            k = mode + "_" + branch + "_"
            z = a[k + "frames"][-1][CUT]
            yield [
                site,
                mode,
                branch,
                dz.min() if branch == "active" else 0,
                dz.max() if branch == "active" else 0,
                span(z),
                a[k + "removed"][CUT].mean(),
                np.percentile(abs(a[k + "removed"][CUT] - ref), 90),
                a[k + "export"].sum(),
                np.percentile(abs(extra), 90) if k == "deformed_active_" else "",
                np.percentile(abs(interaction), 90) if k == "deformed_active_" else "",
            ]


if __name__ == "__main__":
    with open("mesures.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "site rock motion min_dz_m max_dz_m relief_p95_p05_m mean_cut_m p90_abs_cut_change_m export_full_m3 p90_abs_net_change_m p90_abs_interaction_m".split()
        )
        for site in NAMES:
            with np.load(site + ".npz") as a:
                writer.writerows(render(site, a))
