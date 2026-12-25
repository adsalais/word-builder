"""Run paired hillslope storms on a deformed atlas. Outputs are diagnostic only."""

import csv
import sys
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import midrelief
from terrain import Terrain

R = 16
N = 128
CYCLES = 24


def sites(w):
    # Rank exposed slopes with surviving, inclined beds. No ranking by erosion.
    a = w.data
    ids = np.repeat(np.arange(w.n**2), np.diff(a["bed_offsets"]))
    amp = np.hypot(*a["bed_motion"][:, :2].astype(float).T) / 127
    g = np.bincount(
        ids, weights=np.minimum(a["bed_height"], 3) * amp, minlength=w.n**2
    ).reshape(w.n, w.n)
    cover = a["sediment"]
    rank = (
        g
        * (w.protected == 0)
        * (cover < 2)
        * np.hypot(*np.gradient(a["z"], w.h))
        / (1 + cover)
    )
    for _ in range(14):
        i, j = np.unravel_index(rank.argmax(), rank.shape)
        if rank[i, j] <= 0:
            break
        rank[max(0, i - 2) : i + 3, max(0, j - 2) : j + 3] = 0
        yield int((j + 0.5) * w.h), int((i + 0.5) * w.h)


def pair(w, cx, cy):
    control = SimpleNamespace(
        h=w.h, seed=w.seed, protected=w.protected, data=w.data.copy()
    )
    control.data.pop("bed_motion")
    x = cx + (np.arange(N)[None, :] - N // 2) * R
    y = cy + (np.arange(N)[:, None] - N // 2) * R
    runs = []
    for world in [control, w]:
        a = {}
        midrelief.grid(world, x, y, R, a, CYCLES)
        np.testing.assert_allclose(
            a["change"], a["remaining"] - a["cover"] - a["cut"], atol=1e-10
        )
        assert abs(a["change"].sum()) < 1e-8
        runs.append(a)
    ref, case = runs
    np.testing.assert_array_equal(ref["initial"], case["initial"])
    dz = case["change"] - ref["change"]
    diff = abs(case["cut"] - ref["cut"])
    metrics = dict(
        x_m=cx,
        y_m=cy,
        max_incision_diff_m=diff.max(),
        mean_abs_incision_diff_m=diff.mean(),
        max_surface_diff_m=abs(dz).max(),
        mean_abs_surface_diff_m=abs(dz).mean(),
        fraction_over_1cm=np.mean(abs(dz) > 0.01),
        cut_m3=case["cut"].sum() * R**2,
        control_m3=ref["cut"].sum() * R**2,
    )
    return metrics, case, dz


def figure(metrics, a, dz):
    im = Image.new("RGB", (1500, 825), "#10212c")
    d = ImageDraw.Draw(im)

    def text(x, y, t, size=23, color="#e1ecef"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        d.text((x, y), t, font=font, fill=color, anchor="lt")

    text(42, 35, "Érosion régionale   /   24 épisodes de pluie", 40)
    text(
        44,
        100,
        f"Site à {metrics['x_m'] / 1000:g} km est et {metrics['y_m'] / 1000:g} km nord    •    2 048 m de côté    •    maille de 16 m    •    nord en haut",
        24,
        "#a4c7cf",
    )
    top = a["initial"]
    dy, dx = np.gradient(top, R)
    light = (0.65 + dx * 0.6 - dy * 0.48) / np.sqrt(1 + dx**2 + dy**2)
    shade = (0.45 + 0.84 * light)[..., None]
    t = (top - top.min()) / np.ptp(top)
    height = (
        (1 - t[..., None]) * [66, 113, 99] + t[..., None] * [226, 204, 163]
    ) * shade
    cut = np.sqrt(np.clip(a["cut"] / 8, 0, 1))[..., None]
    erosion = (1 - cut) * [25, 52, 68] + cut * [252, 195, 94]
    strength = np.clip(np.arcsinh(abs(dz) / 0.01) / np.arcsinh(30), 0, 1)[..., None]
    effects = (1 - strength) * [34, 50, 63] + strength * np.where(
        dz[..., None] > 0, [255, 159, 78], [65, 193, 248]
    )
    for n, (data, title, legend) in enumerate(
        [
            (
                height,
                "Relief initial commun",
                f"Altitude de {top.min():.0f} à {top.max():.0f} m",
            ),
            (
                erosion,
                "Roche érodée avec déformation",
                "Sombre  0 m     •     Or  8 m ou plus",
            ),
            (
                effects,
                "Écart d’altitude finale",
                "Bleu  plus bas     •     Orange  plus haut",
            ),
        ]
    ):
        x = 42 + n * 482
        text(x, 172, title, 24)
        im.paste(
            Image.fromarray(np.clip(data[::-1], 0, 255).astype("u1")).resize(
                (450, 450), Image.Resampling.NEAREST
            ),
            (x, 218),
        )
        text(x, 688, legend, 20)
    text(
        42,
        750,
        "À droite, altitude avec déformation moins altitude témoin, dépôts compris. Le contraste amplifie les écarts centimétriques.",
        21,
    )
    text(
        42,
        786,
        "Teinte maximale à ±30 cm. La carte centrale indique la profondeur cumulée arrachée au substrat.",
        20,
        "#a4c7cf",
    )
    im.save("erosion.png")


def main(path):
    w = Terrain(path)
    with open("erosion.csv", "w", newline="") as f:
        for i, (cx, cy) in enumerate(sites(w)):
            row, a, dz = pair(w, cx, cy)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            if (cx, cy) == (270000, 354000) or i == 0:
                figure(row, a, dz)
            print(cx, cy, row["max_surface_diff_m"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
