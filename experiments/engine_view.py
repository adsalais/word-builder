"""Render the final atlas without advancing the simulation."""

import numpy as np
from PIL import Image, ImageDraw
from landscape_probe import paint, sheet
from offline_probe import color
from drainage_probe import YEAR


def frame(a, scale=1.5):
    """Picture width and height at a number of pixels per kilometre."""
    rows, cols = a["z"].shape
    k = float(a["spacing"]) / 1000 * scale
    return round(cols * k), round(rows * k)


def lake_alpha(z, water, size):
    """Trace the 1.5 m isobath between cell centres using the local water stage.

    size is the picture side for a square map, or its width and height.
    """
    size = (size, size) if np.isscalar(size) else size
    wet = water > 1.5
    # Carry the nearest high water surface one cell onto the banks.
    # Limit extension to the bank so unrelated low terrain cannot flood.
    stage = np.where(wet, z + water, -np.inf)
    padded = np.pad(stage, 1, constant_values=-np.inf)
    n, m = z.shape
    near = np.maximum.reduce(
        [padded[i : i + n, j : j + m] for i in range(3) for j in range(3)]
    )
    signed = np.where(wet, water - 1.5, np.clip(near - z - 1.5, -120, -0.25))
    sample = max(size[0], 4 * m), max(size[1], 4 * n)
    interpolated = Image.fromarray(signed[::-1].astype("f")).resize(
        sample, Image.Resampling.BILINEAR
    )
    mask = Image.fromarray(np.uint8(np.asarray(interpolated) > 0) * 255)
    return mask.resize(size, Image.Resampling.LANCZOS)


def render(a, path):
    rows, n = a["z"].shape
    h = int(a["spacing"])
    years = int(a["history"][-1, 0])
    im, draw, label = sheet(1576, 1160)
    label(30, 18, "Relief et évolution du continent", 36, bold=True)
    label(
        32,
        74,
        f"Monde {a['seed']}    /    {n * h // 1000} × {rows * h // 1000} km    /    Maille de {h / 1000:g} km    /    {years:,} ans de modèle    /    Nord en haut".replace(
            ",", " "
        ),
        21,
    )
    # Draw subcell rivers at display scale using the original padded stride.
    base = paint(
        dict(a, river=np.zeros_like(a["river"]), lake=np.zeros_like(a["lake"])), h
    )
    scale = 990 / max(rows, n)
    size = round(n * scale), round(rows * scale)
    base = base.resize(size, Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(base)
    for i, j in zip(*np.where(a["river"] & (a["q"] > 5 * YEAR))):
        step = a["step"][i, j]
        y = round(step / (n + 64))
        x = step - y * (n + 64)
        u, v = (j + 0.5) * scale, size[1] - (i + 0.5) * scale
        d.line(
            (u, v, u + x * scale, v - y * scale),
            fill="#1d6291",
            width=1 + int(min(3, np.sqrt(a["width"][i, j] / 32))),
        )
    base.paste((59, 164, 203), (0, 0, *size), lake_alpha(a["z"], a["water"], size))
    im.paste(base, (32 + (990 - size[0]) // 2, 123 + (990 - size[1]) // 2))
    label(
        33,
        1123,
        "Altitude et cours d’eau   •   Le trait des rivières est élargi pour la lecture.",
        17,
    )
    cases = [
        ("rain", "Pluie annuelle", "m/an", (81, 207, 231)),
        ("lava", "Lave émise", "m", (255, 124, 65)),
        ("glacial_cut", "Érosion glaciaire", "m", (166, 227, 255)),
        ("river_cut", "Incision fluviale", "m", (106, 195, 255)),
        ("wave_cut", "Érosion marine", "m", (241, 177, 95)),
        ("sediment", "Dépôts en place", "m", (243, 207, 102)),
    ]
    for k, (key, name, unit, tint) in enumerate(cases):
        x, y = 1050 + 260 * (k % 2), 120 + 336 * (k // 2)
        label(x, y, name, 19, bold=True)
        layer = a[key]
        peak = layer.max()
        intensity = np.sqrt(layer / max(1e-12, peak))
        rgb = color(
            intensity, [0, 0.15, 1], [(49, 69, 75), tuple(0.6 * v for v in tint), tint]
        )
        rgb[a["sea"] & (layer == 0)] = [9, 28, 47]
        small = round(236 * n / max(rows, n)), round(236 * rows / max(rows, n))
        panel = Image.fromarray(np.uint8(rgb[::-1])).resize(
            small, Image.Resampling.BICUBIC
        )
        im.paste(panel, (x, y + 36))
        draw.rectangle((x, y + 280, x + 12, y + 292), fill=tint)
        label(x + 20, y + 274, f"Max. {peak:.1f} {unit}".replace(".", ","), 17)
    label(1050, 1123, "Cumuls sauf pluie et dépôts • Échelles indépendantes", 16)
    im.save(path)
