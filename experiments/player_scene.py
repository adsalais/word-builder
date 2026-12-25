"""Generate one self-contained, fixed-residency WebGL terrain scene."""

import argparse
import base64
import json
from pathlib import Path
import numpy as np
from glacial_relief import surface
from terrain import Terrain
from fractures import volumes, envelope
from octree import index_volumes
from lod_mesh import RINGS, N, mesh, ring, validate, position, collision

import regolith
from refine import interpolate, draw

# Reproducible viewpoints for the 512-cell seed 42 atlas. Positions in mm.
SITES = {
    "faille": ("Diaclases du rempart", 284986000, 738900000, 0.06, 0.76),
    "sousface": ("Pied de la corniche", 438491000, 703334000, 0.1, 0.81),
    "gradin": ("Gradin du cirque", 179161000, 490674000, 3.19, 0.84),
    "rempart": ("Rempart nord", 284954000, 738894000, 0.18, 0.68),
    "cirque": ("Cirque occidental", 179121000, 490656000, 3.2, 0.58),
    "corniche": ("Corniche du massif", 438442000, 703319000, 0.12, 0.69),
    "basalte": ("Sommet volcanique sud", 559000000, 149000000, 2.4, -0.16),
    "crete": ("Crête plissée", 435000000, 657000000, 0.3, -0.17),
    "auge": ("Vallée glaciaire ouest", 179000000, 491000000, -1.3, -0.19),
    "eboulis": ("Dépôts de versant sud-est", 731000000, 215000000, 0.45, -0.1),
    "joueur": ("Versant découvert", 257000000, 729000000, -2.18, -0.19),
    "glacier": ("Glacier du massif nord", 296870400, 752448000, 1.23, -0.12),
    "volcan": ("Anciennes coulées volcaniques", 279000000, 375000000, 2.7, -0.14),
    "mer": ("Rivage", 721893000, 565000000, -0.24, -0.14),
    "riviere": ("Grande rivière", 641091000, 340000000, 1.04, -0.16),
}


def liquid(w, center, z0, site):
    if site == "mer":
        return np.array(
            [
                [x, y, -z0]
                for x, y in [
                    (-15000, -15000),
                    (15000, -15000),
                    (15000, 15000),
                    (-15000, -15000),
                    (15000, 15000),
                    (-15000, 15000),
                ]
            ],
            "<f4",
        )
    faces = []
    if site == "riviere":
        r = w.reaches
        for k in np.flatnonzero(np.max(abs(r.start - center * 0.001), axis=1) < 6000):
            p = r.points(k)
            for a, b in zip(p, p[1:]):
                dx, dy = b[:2] - a[:2]
                n = np.array([-dy, dx]) / np.hypot(dx, dy)

                def point(q, side):
                    return np.r_[
                        q[:2] - center * 0.001 + side * n * (q[2] * 0.5 + 3), q[4] - z0
                    ]

                left, right, end, other = (
                    point(a, 1),
                    point(a, -1),
                    point(b, -1),
                    point(b, 1),
                )
                faces.extend([left, right, end, left, end, other])
            # Cover outside bends with a disk of the local channel radius.
            for q in p:
                o = np.r_[q[:2] - center * 0.001, q[4] - z0]
                theta = np.linspace(0, 2 * np.pi, 25)
                rim = o + np.column_stack((np.cos(theta), np.sin(theta), theta * 0)) * (
                    q[2] * 0.5 + 3
                )
                for a, b in zip(rim, rim[1:]):
                    faces.extend((o, a, b))
    return np.array(faces, "<f4").reshape(-1, 3)


def palette(w, center, cover=False):
    from materials import RGB, LUT

    # 64 m texels sample the continuous property field, never categorical IDs.
    offsets = np.arange(-64, 65) * 64
    x, y = [(c * 0.001 + offsets) / w.h - 0.5 for c in center]
    a = w.data
    rock = a["lithology"]
    deposit = a["cover_type"]
    weight = -np.expm1(-a["sediment"] / 0.4) if cover else 0.0

    def sample(lut):
        layer = (1 - weight) * lut[rock] + weight * lut[deposit]
        return interpolate(layer, x[None, :], y[:, None])

    return np.rint(
        np.stack([sample(c) for c in (*RGB.T, 255 * LUT["roughness"])], axis=-1)
    ).astype("u1")


def near_palette(a):
    from materials import RGB, LUT

    rock = a["lithology"][384:641:2, 384:641:2]
    return np.dstack((RGB[rock], np.rint(255 * LUT["roughness"][rock]).astype("u1")))


def fine_material(a):
    s = np.s_[384:641, 384:641]
    fields = [
        a["resistance"][s],
        a["fracture"][s],
        a["fines"][s] * 14,
        a["weathered"][s] * 35,
    ]
    return np.rint(255 * np.clip(np.stack(fields, axis=-1), 0, 1)).astype("u1")


def detail_template(text, center, z0):
    phase = np.r_[center * 0.001, z0] % 256
    return text.replace(
        "WORLD_PHASE", "vec3(" + ",".join(f"{q:.6f}" for q in phase) + ")"
    )


def bake(a, z0, roof, unit_mm=1):
    z = a["z"]
    # Occlusion from eight horizon samples, plus a directional sun visibility term.
    sky = np.zeros_like(z)
    for i, j in ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)):
        high = np.zeros_like(z)
        for k in (1, 3, 7, 15, 32):
            other = np.roll(roof, (-k * i, -k * j), (0, 1))
            if i:
                other[slice(-k, None) if i > 0 else slice(0, k), :] = -np.inf
            if j:
                other[:, slice(-k, None) if j > 0 else slice(0, k)] = -np.inf
            high = np.maximum(high, (other - roof) / (0.1 * k * np.hypot(i, j)))
        sky += np.arctan(high) / (4 * np.pi)
    light = np.ones_like(z)
    for k in range(1, 72):
        horizon = np.roll(roof, (k, -k), (0, 1)) - roof - 0.074 * k
        horizon[:k, :] = -np.inf
        horizon[:, -k:] = -np.inf
        light = np.minimum(light, np.clip(0.5 - horizon / (0.018 + 0.006 * k), 0, 1))
    albedo = np.clip(
        a["clasts"] * 4
        + 0.45 * a["resistance"]
        + 0.37 * a["ledges"]
        + 0.35
        + 2 * a["gravel"]
        - 5 * a["fines"],
        0,
        1,
    )
    shade = (0.30 + 0.7 * light) * (1 - 0.9 * sky)
    # Dark damp ground after the rain event.
    shade *= 1 - 0.27 * np.clip(13 * a["ponded"] + 4 * a["runoff"], 0, 1)
    mm = np.rint((z - z0) * 1000 / unit_mm).astype(np.int32) + 32768
    if mm.min() < 0 or mm.max() > 65535:
        raise ValueError("scene exceeds height encoding range")
    return np.stack(
        (mm % 256, mm // 256, np.rint(albedo * 255), np.rint(shade * 255)), axis=-1
    ).astype("u1")


def horizon(world, center, z0, z):
    # Base of each annulus uses the exact preceding outer edge, including
    # midpoint samples referenced by the stitched transition triangles.
    prev = np.rint(z[::8, ::8] * 1000).astype(np.float32) * np.float32(0.001)
    vertices = []
    faces = []
    count = 0
    for level in range(1, 9):
        step = 800 << level
        a = (np.arange(129) - 64) * step
        ground = (
            world.sample(center[0] + a, center[1] + a, step, channels=step <= 12800)[
                "z"
            ]
            - z0
        )
        u, v = (center[0] + a[None, :]) / 1000, (center[1] + a[:, None]) / 1000
        ice = surface(world.data["ice"], u / world.h - 0.5, v / world.h - 0.5)
        ground = regolith.ice_surface(world, u, v, ground + z0, ice, False) - z0
        y, x = np.indices((257, 257))
        grid = np.zeros_like(x, float)
        grid[::2, ::2] = ground
        grid[64:193, 64:193] = prev
        f = ring(2, 128, 64, 257)
        v, idx = np.unique(f, return_inverse=True)
        vertices.append(
            np.column_stack(
                (
                    ((x.ravel()[v] - 128) * (step // 200)).astype(np.float32)
                    * np.float32(0.1),
                    ((y.ravel()[v] - 128) * (step // 200)).astype(np.float32)
                    * np.float32(0.1),
                    grid.ravel()[v],
                )
            )
        )
        faces.append(idx.reshape(-1, 3) + count)
        count += len(v)
        prev = ground
    return np.concatenate(vertices).astype("<f4"), np.concatenate(faces).astype("<u4")


def lit_horizon(v, faces):
    """Use one normal for coincident transition vertices across ring boundaries."""
    # PERF (Rust): index shared ring edges during construction to avoid sorting.
    _, ids = np.unique(v, axis=0, return_inverse=True)
    ids = ids.ravel()
    f = faces.reshape(-1, 3)
    a, b, c = v[f].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    sums = np.zeros((len(v), 3))
    for k in range(3):
        np.add.at(sums, ids[f[:, k]], normals)
    sums /= np.maximum(1e-12, np.linalg.norm(sums, axis=1, keepdims=True))
    return np.column_stack((v, sums[ids])).astype("<f4")


def stone_normals(rocks, stats):
    """Signed-byte normals for loose rock only. Sharp walls keep face normals."""
    normals = np.zeros((*rocks.shape[:2], 4), np.int8)
    loose = len(rocks) - sum(
        stats[k]
        for k in (
            "cliff_triangles",
            "spur_triangles",
            "wall_triangles",
            "chip_triangles",
        )
    )
    for start, length in (
        (0, loose),
        (len(rocks) - stats["chip_triangles"], stats["chip_triangles"]),
    ):
        if not length:
            continue
        v = rocks[start : start + length].reshape(-1, 3)
        f = np.arange(len(v)).reshape(-1, 3)
        smooth = lit_horizon(v, f)[:, 3:].reshape(-1, 3, 3)
        a, b, c = v[f].transpose(1, 0, 2)
        face = np.cross(b - a, c - a)
        face /= np.maximum(1e-10, np.linalg.norm(face, axis=1, keepdims=True))
        dot = (smooth * face[:, None, :]).sum(2, keepdims=True)
        amount = 0.88 * np.clip((dot - 0.29) / 0.42, 0, 1)
        n = amount * smooth + (1 - amount) * face[:, None, :]
        n /= np.maximum(1e-10, np.linalg.norm(n, axis=2, keepdims=True))
        normals[start : start + length, :, :3] = np.rint(n * 127).astype(np.int8)
    return normals


def shifts(display, anchors):
    """Vertical displacement per chip at each nested triangular surface."""
    if not anchors:
        return []
    y, x = np.asarray(anchors).T
    levels = []
    for step, _ in RINGS:
        i, j = y - y % step, x - x % step
        u, v = (x - j) / step, (y - i) / step
        z = (
            display[i, j] * (1 - np.maximum(u, v))
            + display[i + step, j + step] * np.minimum(u, v)
            + display[i, j + step] * np.maximum(0, u - v)
            + display[i + step, j] * np.maximum(0, v - u)
        )
        levels.append(np.rint(8000 * (z - display[y, x])).astype(int).tolist())
    return levels


def scene(path, site="joueur"):
    label, cx, cy, angle, pitch = SITES[site]
    center = np.array([cx, cy])
    w = Terrain(path)
    axis = (np.arange(N) - 512) * 100
    a = regolith.sample(w, center[0] + axis, center[1] + axis, marine=site == "mer")
    z = a["z"]
    z0 = round(z[512, 512])
    details = {}
    anchors = []
    rocks = volumes(
        a, center, z0, w.seed, 25, details, anchors, chip_radius=RINGS[-1][1]
    )
    nodes, refs = index_volumes(rocks)
    roof, gap = envelope(z - z0, rocks)
    unit_mm = max(1, int(np.ceil(np.max(abs(z - z0)) * 1000 / 32767)))
    pixels = bake(a, z0, roof + z0, unit_mm)
    display = np.rint((z - z0) * 1000 / unit_mm) * unit_mm * 0.001
    v, f = horizon(w, center, z0, display)
    records = []
    for level in range(4):
        faces = mesh(level)
        report = validate(level, faces)
        ids = np.unique(faces)
        start = position(display, ids, level, 0.0)
        end = position(display, ids, level, 1.0)
        report["max_motion_m"] = float(np.abs(end - start).max())
        records.append(report)
        print(report, flush=True)
    stats = dict(
        **details,
        site=site,
        unit_mm=unit_mm,
        label=label,
        angle=angle,
        pitch=pitch,
        seed=w.seed,
        ice_m=float(a["ice"][512, 512]),
        lava_m=float(a["lava"][512, 512]),
        fines_mm=float(a["fines"].mean() * 1000),
        gravel_mm=float(a["gravel"].mean() * 1000),
        weathered_mm=float(a["weathered"].mean() * 1000),
        moved_m3=float(a["transport"].sum() * 0.01),
        event_m3={
            k: float(a[k].sum() * 0.01)
            for k in (
                "water_exchange",
                "sediment_exchange",
                "rain_input",
                "ponded",
                "infiltrated",
                "to_water",
                "incision",
                "hydraulic_load",
            )
        },
        balance_m3=dict(
            water=float(
                0.01
                * (
                    a["rain_input"]
                    + a["water_exchange"]
                    - a["infiltrated"]
                    - a["ponded"]
                    - a["to_water"]
                ).sum()
            ),
            sediment=float(0.01 * (z - a["pre_rain"] - a["sediment_exchange"]).sum()),
        ),
        erosion_mm=float(1000 * np.maximum(a["pre_rain"] - z, 0).max()),
        deposition_mm=float(1000 * np.maximum(z - a["pre_rain"], 0).max()),
        water_pct=float((a["water"] > z).mean() * 100),
        center_mm=center.tolist(),
        datum=z0,
        levels=records,
        eye_m=collision(z, 51.2, 51.2) + 1.65,
        min_m=z.min(),
        max_m=z.max(),
        max_clast_m=a["clasts"].max(),
        clast_cover_pct=(a["clasts"] > 0.1).mean() * 100,
        context_triangles=len(f),
        rings=RINGS,
        rock_triangles=len(rocks),
        rock_nodes=len(nodes),
        air_samples_10cm=int((gap > 0.1).sum()),
        max_air_m=float(gap.max()),
    )
    print(stats)
    Path(
        "controle-lod.json" if site == "joueur" else f"controle-{site}.json"
    ).write_text(json.dumps(stats, indent=2))
    np.savez_compressed(
        f"sol-{site}.npz",
        **a,
        center_mm=center,
        datum=z0,
        rocks=rocks,
        chip_anchors=np.asarray(anchors),
        rock_nodes=nodes,
        rock_refs=refs,
    )
    stats["shifts"] = shifts(display, anchors)
    text = Path(__file__).with_name("player.html").read_text()
    # Evaluate the dip in local coordinates to keep the shader phase precise.
    dip = draw(w.seed, "dip", 0, 0) * np.pi
    dx = 0.13 * np.cos(dip) - 0.035 * np.sin(dip)
    dy = 0.13 * np.sin(dip) + 0.035 * np.cos(dip)
    X, Y = center * 0.001
    folds = interpolate(
        w.data["folds"], np.array(X / w.h - 0.5), np.array(Y / w.h - 0.5)
    )
    phase = (z0 - dx * X - dy * Y - 0.72 * folds) % 117
    text = detail_template(text, center, z0)
    text = text.replace("LOCAL_BEDS", f"vec3({dx:.9f},{dy:.9f},{phase:.9f})")
    text = text.replace("ICE_DEPTH", f"{stats['ice_m']:.6f}")
    text = text.replace("HEIGHT_UNIT", str(unit_mm) + ".0")
    for key, data in [
        ("HEIGHTS", pixels),
        ("MINERALS", fine_material(a)),
        ("ROCK_PALETTE", palette(w, center)),
        ("SOIL_PALETTE", palette(w, center, True)),
        ("NEAR_PALETTE", near_palette(a)),
        ("HORIZON", lit_horizon(v, f)),
        ("INDEXES", f),
        ("BOULDERS", rocks),
        ("STONE_LIGHT", stone_normals(rocks, stats)),
        ("OCTNODES", nodes),
        ("OCTREFS", refs),
        ("LIQUID", liquid(w, center, z0, site)),
    ]:
        text = text.replace(key, base64.b64encode(data.tobytes()).decode())
    Path(f"terrain-{site}.html").write_text(
        text.replace("SCENEDATA", json.dumps(stats))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas")
    p.add_argument("--site", choices=SITES, default="joueur")
    args = p.parse_args()
    scene(args.atlas, args.site)
