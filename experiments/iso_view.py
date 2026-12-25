"""Generate one comparison plate and a CSV from the three iso_probe outputs."""

import csv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from long_view import CUT, NAMES, shade, tile


def signed(data, limit):
    f = np.clip(abs(data) / limit, 0, 1)[..., None]
    return (1 - f) * [34, 47, 63] + f * np.where(
        data[..., None] > 0, [255, 168, 75], [66, 196, 250]
    )


def main():
    im = Image.new("RGB", (1400, 1490), "#10212c")
    draw = ImageDraw.Draw(im)

    def label(x, y, t, size=22, c="#edf6fa"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), t.replace(".", ","), font=font, fill=c, anchor="lt")

    label(38, 28, "Isostasie régionale", 38)
    label(38, 90, "Relief final", 25)
    label(486, 90, "Mouvement isostatique", 25)
    label(934, 90, "Variation du creusement net", 25)
    label(486, 128, "↑ remontée", 20, "#ffa84b")
    label(642, 128, "↓ affaissement", 20, "#42c4fa")
    label(934, 128, "+ érosion", 20, "#ffa84b")
    label(1090, 128, "− érosion ou dépôt", 20, "#42c4fa")
    rows = []
    for i, site in enumerate(NAMES):
        with np.load(site + ".npz") as a:
            b = a["isostasy"][CUT]
            z = a["coupled_frames"][-1][CUT]
            e = a["control_frames"][-1][CUT] + b - z
            y = 170 + i * 430
            for x, rgb in zip(
                (38, 486, 934),
                (
                    shade(z, *np.percentile(z, [1, 99]), a["r"]),
                    signed(b, 150),
                    signed(e, 4),
                ),
            ):
                im.paste(tile(rgb).resize((370, 370), Image.Resampling.LANCZOS), (x, y))
            label(38, y + 381, NAMES[site])
            label(486, y + 381, f"{b.min():+.1f} à {b.max():+.1f} m")
            label(934, y + 381, f"|écart| au P90    {np.percentile(abs(e), 90):.2f} m")
            rows.append(
                [
                    site,
                    a["steps"][-1],
                    a["gain"],
                    a["length"],
                    a["delay"],
                    b.min(),
                    b.mean(),
                    b.max(),
                    np.percentile(abs(e), 90),
                    *[a[m + "_removed"][CUT].mean() for m in ("control", "coupled")],
                    *[a[m + "_export"].sum() for m in ("control", "coupled")],
                ]
            )
    label(
        38,
        1454,
        "10,24 km de côté  •  nord en haut  •  couleurs saturées à ±150 m pour le mouvement et ±4 m pour le creusement",
        20,
    )
    im.save("isostasie.png")
    with open("mesures.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "site cycles gain length_m delay_years min_m mean_m max_m p90_abs_net_change_m control_cut_m coupled_cut_m control_export_m3 coupled_export_m3".split()
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
