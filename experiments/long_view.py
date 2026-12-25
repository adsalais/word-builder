"""Render three long_erosion.py runs in the current directory."""

import base64
import csv
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from long_erosion import SITES

NAMES = {
    "volcan": "Terrains volcaniques",
    "massif": "Massif montagneux",
    "bassin": "Bassin sédimentaire",
}
CUT = np.s_[16:-16, 16:-16]


def shade(z, lo, hi, r):
    dy, dx = np.gradient(z, r)
    light = (0.63 + 2.7 * (dx - dy)) / np.sqrt(1 + 12 * (dx * dx + dy * dy))
    tone = np.clip((z - lo) / (hi - lo), 0, 1)
    colors = np.array(
        [
            [39, 79, 80],
            [77, 122, 105],
            [160, 166, 119],
            [179, 143, 109],
            [223, 212, 182],
        ]
    )
    rgb = np.stack(
        [np.interp(tone, np.linspace(0, 1, len(colors)), c) for c in colors.T], axis=-1
    )
    return rgb * (0.61 + 0.56 * np.clip(light, -0.76, 1.25))[..., None]


def tile(rgb):
    return Image.fromarray(np.clip(rgb[::-1], 0, 255).astype("u1")).resize(
        (450, 450), Image.Resampling.BICUBIC
    )


def render(a, site, mode, index):
    r = int(a["r"])
    epoch = a["checkpoints"][index]
    ref = a["z"] if mode == "initial" else a[mode + "_frames"][index]
    z = a["deformed_frames"][index]
    diff = (z - ref)[CUT]
    d = abs(diff)
    p50, p90 = np.percentile(d, [50, 90])
    low, high = np.percentile(a["z"][CUT], [1, 99])
    limit = 100 if mode == "initial" else 10
    scale = np.clip(np.arcsinh(30 * d / limit) / np.arcsinh(30), 0, 1)[..., None]
    effect = (1 - scale) * [31, 48, 61] + scale * np.where(
        diff[..., None] > 0, [255, 159, 78], [65, 193, 248]
    )
    im = Image.new("RGB", (1500, 817), "#10212c")
    draw = ImageDraw.Draw(im)

    def label(x, y, t, size=23, c="#ecf1f3"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), t, font=font, fill=c, anchor="lt")

    label(45, 34, f"{NAMES[site]}   /   {epoch} cycles", 40)
    label(
        45,
        100,
        f"{len(d) * r / 1000:g} km de côté  •  maille de {r} m  •  nord en haut  •  même éclairage et même échelle d’altitude".replace(
            ".", ","
        ),
        24,
        "#a4c7cf",
    )
    for i, (title, data) in enumerate(
        [
            (
                {
                    "initial": "Relief initial",
                    "uniform": "Roche uniforme",
                    "flat": "Couches sans déformation",
                }[mode],
                shade(ref, low, high, r)[CUT],
            ),
            ("Couches déformées", shade(z, low, high, r)[CUT]),
            ("Écart d’altitude finale", effect),
        ]
    ):
        x = 45 + i * 480
        label(x, 166, title, 26)
        im.paste(tile(data), (x, 216))

    def distance(v):
        return f"{1000 * v:.1f} mm" if v < 0.01 else f"{v:.2f} m"

    label(
        45,
        699,
        f"Écart absolu médian   {distance(p50)}      •      10 % des points dépassent {distance(p90)}".replace(
            ".", ","
        ),
        25,
    )
    label(
        45,
        760,
        f"À droite, seconde carte moins première carte. Bleu plus bas, orange plus haut. Saturation à ±{limit} m.",
        22,
        "#bdd2dd",
    )
    return im, dict(
        site=site,
        cycle=int(epoch),
        control=mode,
        median_abs_m=p50,
        p90_abs_m=p90,
        mean_abs_m=d.mean(),
        over_1m_pct=100 * np.mean(d > 1),
    )


def main():
    images = {}
    with open("mesures.csv", "w", newline="") as file:
        writer = None
        for site in SITES:
            a = dict(np.load(site + ".npz"))
            for mode in ("initial", "uniform", "flat"):
                for j, cycle in enumerate(a["checkpoints"]):
                    im, row = render(a, site, mode, j)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    if j == 3:
                        im.save(f"{site}-{mode}.png")
                    buf = BytesIO()
                    im.save(buf, format="JPEG", quality=90)
                    images[f"{site}-{mode}-{j}"] = base64.b64encode(
                        buf.getvalue()
                    ).decode()
    text = """<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Érosion régionale</title>
<style>body{background:#091922;color:#e5efef;font:16px system-ui;margin:3vw auto;width:min(95vw,1350px)}nav{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin-bottom:1em}select,button{font:inherit;background:#183847;border:1px solid #477481;color:white;border-radius:6px;padding:.5em}img{width:100%;border-radius:8px}p{color:#acccd4;line-height:1.55}</style>
<h1>Érosion géologique régionale</h1>
<nav><label>Site <select id="site"><option value="volcan">Terrains volcaniques</option><option value="massif">Massif montagneux</option><option value="bassin">Bassin sédimentaire</option></select></label>
<label>Témoin <select id="mode"><option value="initial">Relief initial</option><option value="uniform">Roche uniforme</option><option value="flat">Couches sans déformation interne</option></select></label>
<label>Étape <select id="step">OPTIONS</select></label></nav>
<img id="frame" alt="Reliefs du témoin et du modèle déformé, puis différence des altitudes"><p>Les deux simulations partent du même relief et reçoivent la même pluie. Le témoin uniforme utilise les propriétés moyennes du substrat initial. Le témoin stratifié conserve les couches et désactive seulement leur déformation interne. Le contraste de la carte des écarts est non linéaire.</p>
<p>Les cycles représentent des épisodes accélérés sans équivalence en années. Les limites de la région sont fixes. Les 16 cellules périphériques sont masquées pour limiter leur influence sur la comparaison.</p>
<script>const images=DATA;
function update(){const key=['site','mode','step'].map(id=>document.getElementById(id).value).join('-');document.getElementById('frame').src='data:image/jpeg;base64,'+images[key]}
document.addEventListener('change',update);update()</script></html>"""
    options = "".join(
        f'<option value="{i}" {"selected" if i == 3 else ""}>{v} cycles</option>'
        for i, v in enumerate(a["checkpoints"])
    )
    Path("comparaison.html").write_text(
        text.replace("OPTIONS", options).replace("DATA", json.dumps(images))
    )


if __name__ == "__main__":
    main()
