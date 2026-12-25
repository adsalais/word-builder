"""Reproducible detailed terrain checks on the 512-cell continental preset."""

import argparse
from pathlib import Path
import numpy as np
from terrain import Terrain
from regional_demo import compare, relief, picture
from offline_probe import color
from landscape_probe import sheet
from octree import build, obj
from terrain_viewer import write_viewer
from refine import digest, interpolate


def seams(w):
    for d in (4, 5, 6):
        active = w.plan[d]
        side = 256 >> d
        candidates = []
        for i, j in zip(*np.where(active[:, 1:] != active[:, :-1])):
            x = (j + 1) * side
            heights = w.data["z"][i * side : (i + 1) * side, x]
            k = heights.argmax()
            candidates.append((heights[k], x, i * side + k, active[i, j]))
        altitude, x, y, west = max(candidates)
        xx = x * w.h * 1000 + np.arange(-2, 3) * 100
        yy = (y * w.h + w.h // 2) * 1000 + np.arange(-10, 11) * 100
        low = w.sample(xx, yy, cap=d - 1)["z"]
        high = w.sample(xx, yy)["z"]
        assert np.array_equal(low, high)
        node = w.window(d, x * 2**d - 16, y * 2**d + 2 ** (d - 1) - 8, 32, 16)
        assert np.all(node["eligible"][:, 15:17] == 0)
        assert node["eligible"].max() == 1
        assert np.all(node["change"][:, 15:17] == 0)
        print(
            "transition",
            d - 1,
            d,
            "east_m",
            x * w.h,
            "north_m",
            yy[10] / 1000,
            "height_error_m",
            abs(low - high).max(),
            "gradient_error",
            max(
                abs(a - b).max()
                for a, b in zip(np.gradient(low, 0.1), np.gradient(high, 0.1))
            ),
        )


def regional(a):
    im, _, t = sheet(1510, 684)
    t(22, 16, "Massif nord   /   Géologie et érosion locale", 34, bold=True)
    t(
        23,
        69,
        "Quatre régions jointives    •    16 × 16 km    •    Maille de 31,25 m    •    Nord en haut",
        21,
    )
    z = a["z"]
    geo = color(
        a["resistance"], [0, 0.5, 1], [(158, 99, 66), (198, 166, 123), (111, 159, 158)]
    )
    geo *= 1 - 0.8 * a["fracture"][..., None]
    hill = relief(z, 31.25, z.min(), z.max(), 470)
    delta = a["change"]
    limit = abs(delta).max()
    diff = color(
        np.sign(delta) * np.sqrt(abs(delta) / limit),
        [-1, 0, 1],
        [(251, 156, 92), (18, 43, 59), (87, 225, 199)],
    )
    for i, (name, panel, legend) in enumerate(
        (
            ("Relief", hill, f"{z.min():.0f} à {z.max():.0f} m"),
            (
                "Couches reconstruites",
                picture(geo, 470),
                "Ocre  tendre    •    Vert  dur    •    Noir  fractures",
            ),
            (
                "Transport au dernier niveau",
                picture(diff, 470),
                f"Érosion  −{limit:.2f} m    •    Dépôt  +{limit:.2f} m",
            ),
        )
    ):
        x = 24 + 496 * i
        t(x, 118, name, 22, bold=True)
        im.paste(panel, (x, 160))
        t(x, 640, legend.replace(".", ","), 17)
    im.save("geologie.png")


def river(w):
    reaches = w.reaches
    assert np.all(reaches.ends[2][1] <= reaches.ends[2][0] + 1e-8)
    k = np.argmax(reaches.ends[0][0])
    line = reaches.points(k)
    x, y, width, depth, stage, q = line[8]
    print(
        "reach_id",
        reaches.ids[k],
        "width_m",
        width,
        "depth_m",
        depth,
        "stage_m",
        stage,
        "discharge_m3s",
        q / 31557600,
    )
    # Check every station on the selected reach against the surface.
    for u, v, _, h, z, _ in line:
        surface, water = reaches.carve(
            np.array([[u]]), np.array([[v]]), np.array([[999.0]])
        )
        assert np.isclose(surface[0, 0], z - h, atol=1e-7) and np.isclose(
            water[0, 0], z
        )
    X = round(x * 1000) + np.arange(-256, 257) * 5000
    Y = round(y * 1000) + np.arange(-256, 257) * 5000
    a = w.sample(X, Y, 5000)
    z = a["z"]
    im, d, t = sheet(1380, 844)
    t(24, 16, "Fleuve   /   Du réseau continental au lit local", 33, bold=True)
    t(
        25,
        70,
        "Secteur de 2,56 km de côté    •    Pas de 5 m    •    Coupe perpendiculaire au cours d’eau",
        20,
    )
    ridge = np.array(relief(z, 5, z.min(), z.max(), 513))
    ridge[np.isfinite(a["water"])[::-1]] = [62, 182, 214]
    from PIL import Image

    im.paste(Image.fromarray(ridge).resize((676, 676)), (25, 125))
    tangent = line[9, :2] - line[7, :2]
    normal = np.array([tangent[1], -tangent[0]]) / np.linalg.norm(tangent)
    for sign in (-1, 1):
        d.line(
            (
                363 + normal[0] * 12 * sign,
                463 - normal[1] * 12 * sign,
                363 + normal[0] * 45 * sign,
                463 - normal[1] * 45 * sign,
            ),
            fill="white",
            width=3,
        )
    t(749, 172, "Section au milieu du tronçon", 25, bold=True)
    for n, label in enumerate(
        (
            f"Largeur   {width:.2f} m",
            f"Profondeur   {depth:.2f} m",
            f"Débit hérité   {q / 31557600:.1f} m³/s",
        )
    ):
        t(751, 226 + n * 41, label.replace(".", ","), 21)
    dist = np.linspace(-60, 60, 601)
    profile, _ = reaches.carve(
        x + dist * normal[0], y + dist * normal[1], np.full_like(dist, stage + 4)
    )
    curve = [
        (float(1040 + 4.65 * j), float(508 - 36 * (v - stage)))
        for j, v in zip(dist, profile)
    ]
    d.polygon(curve + [(1319, 731), (761, 731)], fill="#97694a")
    d.polygon([p for p in curve if p[1] >= 508], fill="#368cad")
    d.line(curve, fill="#efcc94", width=3)
    t(767, 756, "Coupe schématique   •   Hauteurs amplifiées", 17)
    im.save("fleuve.png")
    np.savez_compressed("fleuve.npz", **a, x_mm=X, y_mm=Y, stations=line)


def demo(path):
    w = Terrain(path)
    if w.n != 512 or w.seed != 42:
        raise ValueError("demo coordinates require atlas-versants, seed 42")
    for d in (3, 4, 5, 6):
        a = compare(w, d, 148 * (2**d) // 256, 378 * (2**d) // 256 - 1)
    regional(a)
    seams(w)
    river(w)
    # Select a steep exposed, fractured sector close to the crest.
    yy, xx = np.indices(a["z"].shape)
    cover = interpolate(
        w.data["sediment"],
        (37 * 256 + xx + 0.5) / 64 - 0.5,
        (93 * 256 + yy + 0.5) / 64 - 0.5,
    )
    index = np.argmax(
        a["fracture"] * np.hypot(*np.gradient(a["z"])) * np.exp(-cover / 2)
    )
    i, j = np.unravel_index(index, a["z"].shape)
    x = int(((37 * 256 + j + 0.5) * 31.25) // 25.6)
    y = int(((93 * 256 + i + 0.5) * 31.25) // 25.6)
    tree = build(w, 2, x, y)
    side = build(w, 2, x + 1, y)
    np.testing.assert_array_equal(tree["z"][:, -1], side["z"][:, 0])
    np.savez_compressed("octree.npz", **tree)
    obj(tree, "terrain.obj")
    write_viewer(tree, "versant-3d.html")
    print(
        "octree",
        x,
        y,
        "bounds",
        tree["z"].min(),
        tree["z"].max(),
        "nodes",
        len(tree["nodes"]),
        "leaves",
        sum(tree["nodes"]["level"] == 0),
        "triangles",
        len(tree["triangles"]),
        "checksum",
        digest(tree),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas", type=Path)
    demo(p.parse_args().atlas)
