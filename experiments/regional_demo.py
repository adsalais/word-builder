"""Generate the continental hillslope comparison and a real four-node seam check."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
from time import perf_counter
import tracemalloc
import numpy as np
from PIL import Image
from landscape_probe import sheet
from offline_probe import color
from refine import Regions, digest, SIZE


def relief(z, r, lo, hi, size):
    v = np.clip((z - lo) / max(1, hi - lo), 0, 1)
    rgb = color(
        v,
        [0, 0.15, 0.4, 0.65, 0.85, 1],
        [
            (45, 90, 87),
            (95, 135, 94),
            (179, 164, 103),
            (158, 121, 90),
            (184, 172, 166),
            (250, 252, 250),
        ],
    )
    gy, gx = np.gradient(z, r)
    shade = np.clip(
        0.93 + 0.52 * (gy - gx) / np.sqrt(0.015 + gx**2 + gy**2), 0.36, 1.34
    )
    return picture(rgb * shade[..., None], size)


def picture(rgb, size):
    return Image.fromarray(np.uint8(np.clip(rgb[::-1], 0, 255))).resize(
        (size, size), Image.Resampling.BICUBIC
    )


def slopes(old, a, path):
    assert np.array_equal(old["initial"], a["initial"]) and np.array_equal(
        old["history"][:, 0], a["history"][:, 0]
    )
    im, draw, t = sheet(1460, 825)
    t(28, 16, "Massif nord   /   Évolution des versants", 34, bold=True)
    t(
        28,
        70,
        "Même terrain initial   •   100 000 ans de modèle   •   Secteur de 200 × 200 km   •   Maille de 2 km",
        20,
    )
    box = np.s_[340:440, 115:215]
    hi = max(old["z"][box].max(), a["z"][box].max())
    for i, b in enumerate((old, a)):
        x = 28 + 475 * i
        t(
            x,
            120,
            ["Sans transport gravitaire", "Avec transport gravitaire"][i],
            23,
            bold=True,
        )
        im.paste(relief(b["z"][box], 2000, 0, hi, 450), (x, 162))
    d = a["z"][box] - old["z"][box]
    limit = max(1, np.percentile(abs(d), 99))
    t(978, 120, "Variation d’altitude", 23, bold=True)
    im.paste(
        picture(
            color(
                d, [-limit, 0, limit], [(255, 151, 78), (22, 49, 65), (79, 221, 210)]
            ),
            450,
        ),
        (978, 162),
    )
    t(978, 622, f"Orange  −{limit:.0f} m      •      Turquoise  +{limit:.0f} m", 18)
    t(28, 630, "Profil ouest-est à 757 km du bord sud", 19)
    for i, b in enumerate((old, a)):
        line = b["z"][378, 115:215]
        draw.line(
            [(28 + 1395 * j / 99, 782 - 122 * v / hi) for j, v in enumerate(line)],
            fill=["#ffaf70", "#70e7e4"][i],
            width=3,
        )
    t(
        29,
        793,
        "Orange   Sans transport         Turquoise   Avec transport         Les écarts incluent les effets sur les glaciers et les rivières.",
        17,
    )
    im.save(path)


def compare(world, depth, x, y):
    # x,y identify the southwest node. Load in a different order than computed.
    keys = [(x + i, y + j) for j in range(2) for i in range(2)]
    with tempfile.TemporaryDirectory() as cache:
        with ThreadPoolExecutor(2) as pool:
            result = list(
                pool.map(lambda p: world.tile(depth, *p, cache), reversed(keys))
            )
        tiles = [world.tile(depth, *p, cache) for p in keys]
        assert [digest(t) for t in tiles] == [digest(t) for t in reversed(result)]
        print("cache_bytes", sum(f.stat().st_size for f in Path(cache).rglob("*.npz")))
    full = world.window(depth, x * SIZE, y * SIZE, 2 * SIZE, 2 * SIZE)
    for i, node in enumerate(tiles):
        j, k = divmod(i, 2)
        for key in ("z", "predictor", "parent", "rock", "stock", "delta", "change"):
            np.testing.assert_array_equal(
                node[key],
                full[key][..., j * SIZE : (j + 1) * SIZE, k * SIZE : (k + 1) * SIZE],
            )
    crossings = 0
    for i, j, side, other in [
        (0, 1, "east", "west"),
        (2, 3, "east", "west"),
        (0, 2, "north", "south"),
        (1, 3, "north", "south"),
    ]:
        np.testing.assert_array_equal(tiles[i][side], -tiles[j][other])
        crossings += np.count_nonzero(tiles[i][side])
    print(
        "depth",
        depth,
        "spacing",
        full["spacing"],
        "fluxes",
        crossings,
        "changed",
        np.count_nonzero(full["change"]),
        "max_m",
        abs(full["change"]).max(),
    )
    print("checksums", *[digest(t) for t in tiles])
    return full


def show(full, path):
    z = full["z"]
    r = float(full["spacing"])
    im, draw, t = sheet(1460, 910)
    t(28, 16, "Raffinement régional   /   Massif nord", 34, bold=True)
    t(
        28,
        72,
        f"Quatre régions de 256 × 256 cellules   •   {len(z) * r / 1000:g} km de côté   •   Pas de {r:g} m   •   Nord en haut".replace(
            ".", ","
        ),
        20,
    )
    t(28, 123, "Relief après transport", 23, bold=True)
    t(764, 123, "Variation du dernier niveau", 23, bold=True)
    im.paste(relief(z, r, z.min(), z.max(), 680), (28, 165))
    delta = full["change"]
    limit = max(1e-6, abs(delta).max())
    rgb = color(
        np.sign(delta) * np.sqrt(abs(delta) / limit),
        [-1, 0, 1],
        [(255, 160, 91), (19, 43, 59), (86, 234, 216)],
    )
    im.paste(picture(rgb, 680), (764, 165))
    for x in (28, 764):
        for j in (0, 680):
            draw.line(
                (x + 340, 165 + j, x + 340, 165 + j + (8 if j == 0 else -8)),
                fill="white",
                width=2,
            )
            draw.line(
                (x + j, 505, x + j + (8 if j == 0 else -8), 505), fill="white", width=2
            )
    t(
        28,
        860,
        f"Altitude de {z.min():.0f} à {z.max():.0f} m   •   Les graduations marquent les limites.",
        17,
    )
    t(
        764,
        860,
        f"Orange  −{limit:.2f} m    •    Turquoise  +{limit:.2f} m    •    Échelle racine carrée".replace(
            ".", ","
        ),
        17,
    )
    im.save(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas")
    parser.add_argument("--control")
    args = parser.parse_args()
    world = Regions(args.atlas)
    if world.n != 512:
        parser.error("demo requires the 512-cell preset")
    if args.control:
        with np.load(args.control) as a, np.load(args.atlas) as b:
            slopes(dict(a), dict(b), "versants.png")
    for d in (1, 2, 3, 4, 5, 6):
        x, y = (148 << d) // 256, (378 << d) // 256
        if d == 6:
            y -= 1
        full = compare(world, d, x, y)
    show(full, "regions.png")
    np.savez_compressed("region.npz", **full)
    np.savetxt(
        "coupe.csv",
        np.column_stack(
            [
                np.arange(512) * 31.25 + 15.625,
                full["parent"][256],
                full["predictor"][256],
                full["z"][256],
                full["change"][256],
            ]
        ),
        delimiter=",",
        header="east_m,parent_m,predictor_m,solved_m,change_m",
        comments="",
    )
    tracemalloc.start()
    start = perf_counter()
    world.tile(6, x, y)
    print(
        "cold_tile_seconds",
        perf_counter() - start,
        "traced_peak_bytes",
        tracemalloc.get_traced_memory()[1],
    )
