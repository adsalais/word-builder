"""Drainage scale comparison at a common physical grid spacing."""

import numpy as np
from offline_probe import structure, smooth, interp, color, OUT
from relief_probe import field
from drainage_probe import flow, paths, points, sheet
from channel_probe import build
from PIL import Image, ImageDraw


def terrain(seed, width, h, capture=None):
    t = np.arange(-16000 + h / 2, width + 16000, h)
    x, y = np.meshgrid(t, t)
    n = len(x)
    pad = 16000 // h
    core = np.s_[pad:-pad, pad:-pad]

    def g(key, period):
        return field(seed, key, x, y, period)

    warp = [
        0.055 * width * g(k, width * 0.32)
        + 3500 * g(k + 1, 19000)
        + 1200 * g(k + 2, 7000)
        + 350 * g(k + 3, 2600)
        for k in (0, 10)
    ]
    stride = 500 // h
    xy = np.stack(
        [
            a.reshape(n // stride, stride, n // stride, stride).mean((1, 3))
            for a in (x + warp[0], y + warp[1])
        ],
        2,
    )
    guides = {} if capture is not None else None
    crust, _, up, f = structure(
        seed,
        coordinates=xy,
        width=width,
        provinces=6 if width == 64000 else 12,
        tectonics=guides,
    )
    root = np.maximum(0, up)
    for k in range(60):
        if k < 25:
            crust = smooth(crust)
        root = smooth(root)
    root, crust, up, f = [interp(a, n) for a in (root, crust, up, f)]
    belt = np.clip(root / 160, 0, 1.4)
    z = (
        0.44 * crust
        + 0.66 * up
        + 600 * g(30, width * 0.48)
        + 235 * g(31, 22500)
        + 92 * g(32, 8600)
    )
    z += belt * (710 + 290 * g(55, 15500))
    for k, period in enumerate((12500, 6300, 3100, 1600)):
        z += (0.25 + 0.5 * f + belt) * (0.5 - abs(g(40 + k, period))) * 260 * 0.54**k
    z += 38 * g(51, 3100) + 17 * g(52, 1500)
    z -= np.quantile(z[core], 0.40)
    edge = np.minimum.reduce(
        [x + 16000, y + 16000, width + 16000 - x, width + 16000 - y]
    )
    taper = np.clip((edge - 1000) / 11000, 0, 1)
    if capture is not None:
        capture.update(
            crust=crust, up=up, fracture=f, guide=guides[8], taper=taper, x=x, y=y
        )
    return z * taper - 850 * (1 - taper), core


def run(seed, width, h=500):
    z, core = terrain(seed, width, h)
    n = len(z)
    for epoch in range(4):
        (sea, lake, idx, p, depth, area, q), other, f, _ = flow(z, 1e6 / h**2, -1, h)
        if epoch == 3:
            break
        # Implicit downstream-first incision.
        coef = (0.85 * 125 / h * np.sqrt(area / 1e6) * (~lake)).ravel().tolist()
        bed = z.ravel().tolist()
        p, other, f = map(lambda a: a.tolist(), (p, other, f))
        for i in idx[::-1].tolist():
            j, k, w = p[i], other[i], f[i]
            u = coef[i] * (1 - w) * (1 if abs(j - i) in (1, n) else 0.70710678)
            v = coef[i] * w * (1 if abs(k - i) in (1, n) else 0.70710678)
            bed[i] -= (
                u * max(0, bed[i] - max(0, bed[j]))
                + v * max(0, bed[i] - max(0, bed[k]))
            ) / (1 + u + v)
        z = np.array(bed).reshape(z.shape)
        z += 0.08 * (smooth(z) - z)
    mask = (area >= 5e6) & ~(sea | lake) & (q > 0)
    a = dict(
        z=z[core],
        sea=sea[core],
        depth=depth[core],
        lake=lake[core],
        q=q[core],
        area=area[core],
        river=mask[core],
        step=(p - np.arange(p.size)).reshape(z.shape)[core],
        spacing=h,
        stride=n,
    )
    nxt, prev, lines = paths(a)
    offset = np.zeros((*a["z"].shape, 2))
    for (i, j), xy in points(a, nxt).items():
        offset[i, j] = (xy - [j, i]) * h
    a["offset_xy_m"] = offset
    c = build(a)
    a.update({key: c[key] for key in ("width_m", "depth_m", "discharge_m3s")})
    return a


def report(seed, a):
    nxt, _, _ = paths(a)
    z = a["z"]
    n = len(z)
    h = int(a["spacing"])
    mouths = [v for v, t in nxt.items() if min(t) >= 0 and max(t) < n and a["sea"][t]]
    assert mouths
    outlet = max(mouths, key=lambda t: a["q"][t])
    metrics = [
        seed,
        int(n * h / 1000),
        h,
        100 * a["lake"].mean(),
        a["area"][outlet] / 1e6,
        a["discharge_m3s"][outlet],
        a["width_m"][outlet],
        a["depth_m"][outlet],
        a["width_m"].max(),
        a["depth_m"].max(),
    ]
    print("%d %d %d %.3f %.2f %.3f %.3f %.3f %.3f %.3f" % tuple(metrics), flush=True)
    return outlet, metrics


def draw(a, mouth):
    z = a["z"]
    n = len(z)
    size = 1536
    h = int(a["spacing"])
    land = color(
        z,
        [0, 100, 300, 550, 850, 1150, 1500, 1900, 2350],
        [
            (74, 134, 106),
            (105, 156, 100),
            (154, 178, 107),
            (200, 187, 124),
            (198, 158, 105),
            (164, 123, 95),
            (150, 126, 116),
            (210, 202, 183),
            (254, 251, 242),
        ],
    )
    water = color(
        z,
        [-1000, -400, -150, -50, 0],
        [(10, 35, 60), (19, 59, 86), (23, 88, 114), (40, 136, 149), (112, 191, 180)],
    )
    rgb = np.where(a["sea"][:, :, None], water, land)
    rgb[a["lake"]] = [59, 164, 203]
    dy, dx = np.gradient(z, h)
    shade = np.clip(
        0.96 - 0.45 * (dx + dy) / np.sqrt(0.035 + dx * dx + dy * dy), 0.5, 1.3
    )
    shade[a["sea"] | a["lake"]] = 1
    im = Image.fromarray(
        np.uint8(np.clip(rgb * shade[:, :, None], 0, 255))[::-1]
    ).resize((size, size), Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(im)

    def xy(v):
        i, j = v
        x, y = a["offset_xy_m"][v] / h if min(v) >= 0 and max(v) < n else (0, 0)
        return ((j + x + 0.5) * size / n, size - (i + y + 0.5) * size / n)

    nxt, _, _ = paths(a)
    for i, j in nxt.items():
        w = a["width_m"][i]
        if w >= 0.4:
            d.line([xy(i), xy(j)], fill="#145883", width=max(1, round(w * 0.6)))
    x, y = xy(mouth)
    for r, c in [(17, "#102b3c"), (14, "#ffec91")]:
        d.ellipse((x - r, y - r, x + r, y + r), outline=c, width=3)
    return im


def present(data):
    print(
        "seed side_km grid_m potential_lakes_pct mouth_area_km2 mouth_Q_m3s mouth_width_m mouth_depth_m max_width_m max_depth_m"
    )
    panels = {}
    for key, a in data:
        seed, side, h = key
        v, stats = report(seed, a)
        if seed == 42:
            im = draw(a, v)
            im.save(OUT / f"large-{side}-{h}.png")
            panels[side, h] = im, stats
    if all((side, 500) in panels for side in (64, 256, 512)):
        img, d, label = sheet(1570, 775)
        label(
            27,
            18,
            "Du bassin versant à la mer   /   Trois tailles de région",
            31,
            bold=True,
        )
        label(
            27,
            72,
            "Graine 42    •    Maille de 500 m    •    Le cercle jaune indique l’embouchure au débit potentiel le plus élevé.",
            21,
        )
        for k, side in enumerate((64, 256, 512)):
            x = 27 + 515 * k
            im, t = panels[side, 500]
            label(x, 122, f"{side} × {side} km", 23, "#ffce80", True)
            img.paste(im.resize((485, 485), Image.Resampling.LANCZOS), (x, 164))
            label(
                x,
                663,
                (
                    "Bassin    %s km²    •    Débit    %.1f m³/s" % (round(t[4]), t[5])
                ).replace(".", ","),
                19,
            )
            label(
                x,
                700,
                (
                    "Largeur    %.1f m    •    Profondeur    %.2f m" % (t[6], t[7])
                ).replace(".", ","),
                19,
            )
        label(
            27,
            742,
            "Terrains indépendants. Les dépressions sont remplies au seuil de débordement. Les débits précèdent les pertes dans les lacs.",
            17,
        )
        img.save(OUT / "large-comparison.png")


CASES = [(s, k, 500) for s in (7, 42, 137) for k in (64, 256)] + [
    (42, 256, 250),
    (42, 512, 500),
]

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Only run the 64 km and 256 km maps for seed 42",
    )
    cases = CASES[2:4] if parser.parse_args().quick else CASES
    present(((s, k, h), run(s, k * 1000, h)) for s, k, h in cases)
