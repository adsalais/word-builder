"""Successive process trials on one 256 km region, with a 16 km outer buffer."""

import numpy as np
from large_probe import terrain
from relief_probe import field
from offline_probe import smooth, OUT, route, rainfall, color
from drainage_probe import flow, sheet
from volcanic_world_probe import flow as spread
from glacier import Ice
from lake_history_probe import network, evolve
from PIL import Image, ImageDraw

H = 500
CORE = np.s_[32:-32, 32:-32]
SEED = 42


def blur(a, scale):
    # Gaussian low-pass, reflected padding avoids wrap-around.
    pad = max(4, int(3 * scale))
    z = np.pad(a, pad, mode="reflect")
    y = np.fft.fftfreq(z.shape[0])[:, None]
    x = np.fft.rfftfreq(z.shape[1])[None, :]
    return np.fft.irfft2(
        np.fft.rfft2(z) * np.exp(-2 * np.pi**2 * scale**2 * (x * x + y * y)), s=z.shape
    )[pad:-pad, pad:-pad]


def uplift():
    a = {}
    original, _ = terrain(SEED, 256000, H, a)
    x, y, u = a["x"], a["y"], a["up"]

    def g(k, size):
        return field(SEED, k, x, y, size)

    # Distribute compressive uplift over two widths. Vary fold phase along strike.
    stress = blur(np.maximum(0, u), 12)
    root = blur(stress, 23)
    belt = np.clip((stress + root * 0.65) / 80, 0, 1.35)
    old = blur(original, 18)
    phase = blur(np.maximum(0, u), 7) / 29 + 2 * g(61, 17500) + g(62, 8500)
    ranges = belt * (
        760 + 380 * g(63, 33000) + 142 * np.cos(phase) + 95 * np.sin(phase * 2.15)
    )
    high = (
        140 * (0.45 - abs(g(64, 7800)))
        + 75 * (0.45 - abs(g(65, 4000)))
        + 31 * g(66, 2100)
    )
    base = blur(a["crust"], 13) * 0.38 + 620 * g(30, 122880) + 145 * g(31, 22500)
    basin = 170 * np.minimum(g(75, 53000), 0) * (1 - np.minimum(1, belt))
    z = base + basin + ranges + high * (0.13 + belt) + 0.12 * u
    z -= np.quantile(z[CORE], 0.40)
    t = a["taper"]
    z = z * t - 850 * (1 - t)
    a.update(
        belt=belt,
        old=old,
        rock=np.clip(0.95 + 0.5 * g(68, 12500), 0.45, 1.55),
        original=original,
    )
    return z, a


def cycle(z, rock, level=0, deposit=False, spacing=H):
    data, s, f, _ = flow(z - level, 4, -1, spacing)
    sea, lake, idx, p, depth, area, q = data
    coeff = 0.19 * (H / spacing) * np.sqrt(area / 1e6) * rock * (~lake)
    eroded = incision(z, level, idx, p, s, f, coeff)
    bed = z - eroded
    if deposit:
        # Route detached solids in equivalent meters on equal-area cells.
        load = eroded.ravel().tolist()
        settling = np.zeros_like(z)
        trapped = settling.ravel()
        dy, dx = np.gradient(bed, spacing)
        cap = (
            np.where(lake, np.minimum(14, depth), 8 * np.exp(-np.hypot(dx, dy) / 0.012))
            .ravel()
            .tolist()
        )
        for i in idx.tolist():
            here = min(cap[i], load[i])
            trapped[i] = here
            left = load[i] - here
            load[p[i]] += left * (1 - f[i])
            if f[i]:
                load[s[i]] += left * f[i]
        # A flood-fill exit path is not a physical channel across a submerged bed.
        # Share its captured sediment over the connected pool without exceeding capacity.
        from lake_probe import basins

        room = np.asarray(cap)
        for group in basins(lake):
            if len(group) > 1:
                captured = trapped[group].sum()
                trapped[group] = room[group] * (captured / room[group].sum())
        marine = np.array(load).reshape(z.shape) * sea
        fan = blur(marine, 2.4) * sea
        # Redistribute only within the wet shelf. Keep any excess as export.
        fan *= marine.sum() / max(1e-12, fan.sum())
        fan = np.minimum(fan, np.minimum(12, np.maximum(0, level + 0.4 - bed)))
        export = marine.sum() - fan.sum()
        assert export >= -1e-7 and np.isclose(
            eroded.sum(), settling.sum() + fan.sum() + export, atol=1e-6
        )
        bed += settling + fan
    return bed + 0.12 * (smooth(bed) - bed)


def age(z, a, stage):
    if stage <= 1:
        return z
    x, y, t = a["x"], a["y"], a["taper"]
    if stage >= 5:
        # Inherited broad uplands with a later, more localized rejuvenation.
        old = np.clip((a["old"] - 100) / 600, 0, 1) * t
        z = z + old * (160 + 85 * field(SEED, 78, x, y, 21000))
        recent = (
            a["belt"] * np.clip(0.48 + 0.62 * field(SEED, 79, x, y, 64000), 0, 1) * t
        )
        z -= recent * 330
    if stage >= 4:
        # Broad continental shelf before a lowstand and transgression.
        shelf = np.clip(-z / 280, 0, 1)
        z = z + t * 165 * shelf * np.exp(-np.maximum(0, -z - 280) / 320)
    for k in range(10):
        if stage >= 5 and k >= 7:
            z += 110 * recent
        sea = (0, -15, -40, -75, -90, -90, -70, -42, -15, 0)[k] if stage >= 4 else 0
        z = cycle(z, a["rock"], sea, stage >= 3)
    return z


def cold_cycle(z, a, cap=8, spacing=H):
    from lake_probe import outlets

    x, y, g = a["x"], a["y"], a["guide"]
    factor = spacing / H
    interior = (
        (x > 6000 * factor)
        & (x < 250000 * factor)
        & (y > 6000 * factor)
        & (y < 250000 * factor)
    )
    arc = interior & g["arc"] & (z > 0)
    score = g["score"] + 0.22 * field(SEED, 81, x, y, 19000) + z / 2400
    vents = []
    for _ in range(int(5 * factor)):
        if not arc.any():
            break
        i, j = np.unravel_index(np.where(arc, score, -np.inf).argmax(), x.shape)
        vents.append((i, j))
        arc &= (x - x[i, j]) ** 2 + (y - y[i, j]) ** 2 > (26000 * np.sqrt(factor)) ** 2
    assert vents
    inside = interior & (g["interior"] > 10000) & (z > 0)
    i, j = np.unravel_index(
        np.where(inside, field(SEED, 82, x, y, 32000), -np.inf).argmax(), x.shape
    )
    lava = np.zeros_like(z)
    ice = Ice(z.shape, spacing)
    loose = np.zeros_like(z)
    deep = np.full_like(z, np.inf)
    for e in range(1, 9):
        sites = []
        if e in (1, 2, 4):
            sites.extend((x[i0, j0], y[i0, j0], 4200 * factor, 295) for i0, j0 in vents)
        if e in (1, 4, 8):
            dx, dy = g["motion"][g["owner"][i, j]] * 250 * (e - 1)
            sites.append((x[i, j] - dx, y[i, j] - dy, 3200 * factor, 210))
        for cx, cy, r, h in sites:
            pulse = spread(
                z, h * np.maximum(0, 1 - np.hypot(x - cx, y - cy) / r), 4, spacing
            )
            z = z + pulse
            lava += pulse
        sea, lake, *_ = route(z)
        dry = ~(sea | lake)
        rain = rainfall(np.where(sea, 0, z), sea, spacing)
        runoff = (
            0.7 * np.maximum(0, rain - 0.02 * (23 - 0.0065 * np.maximum(z, 0))) * dry
        )
        for _ in range(4):
            _, lift, cut, release = ice.step(e, 50, z, dry, runoff, loose, deep)
            loose += release - lift
            z += release - lift - cut
    assert np.isclose(ice.ledger[0], ice.ledger[1:].sum())
    assert np.isclose(ice.wear.sum(), ice.delivered.sum() + ice.debris.sum())
    z = cycle(z, a["rock"], 0, True, spacing)
    data, _, _, _ = flow(z, 4, -1, spacing)
    sea, lake, idx, p, depth, area, q = data
    cut = outlets(z, lake, p, depth, q, cap)
    return cut, dict(
        ice=ice.peak,
        wear=ice.wear,
        lava=lava,
        vent=np.array(vents + [(i, j)]),
        outlet_cut=z - cut,
    )


def snapshot(z, history=False, variant="combined", spacing=H):
    data, s, f, direct = flow(z, 4, -1, spacing)
    sea, lake, idx, p, depth, area, q = data
    original = lake.copy()
    if history:
        net = network(SEED, (z, *data), spacing=spacing, margin=32 * spacing)
        for b in net[0]:
            b.recharge = direct.flat[b.cells].sum()
        assert np.isclose(
            sum(b.recharge for b in net[0]) + direct[sea].sum(), net[2].sum()
        )
        states, _, water, solids = evolve(net, variant)
        bed = z.copy()
        depth = np.zeros_like(z)
        for k, b in enumerate(net[0]):
            floor, h, _, _ = states[k]
            bed.flat[b.cells] = np.maximum(bed.flat[b.cells], floor)
            depth.flat[b.cells] = np.maximum(0, h - bed.flat[b.cells])
        assert np.isclose(depth.sum() * spacing**2, water[5], rtol=1e-8)
        assert np.isclose((bed - z).sum() * spacing**2, solids[3], rtol=1e-8)
        z = bed
        lake = depth > 1.5
    river = (area >= 5e6) & ~(sea | original) & (q > 0)
    return {
        k: v[CORE]
        for k, v in dict(
            z=z,
            sea=sea,
            lake=lake,
            river=river,
            depth=depth,
            q=q,
            area=area,
            step=(p - np.arange(p.size)).reshape(z.shape),
        ).items()
    }


def paint(a, spacing=H):
    z = a["z"]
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
    sea = color(
        z,
        [-1000, -400, -150, -50, 0],
        [(10, 35, 60), (19, 59, 86), (23, 88, 114), (40, 136, 149), (112, 191, 180)],
    )
    rgb = np.where(a["sea"][:, :, None], sea, land)
    rgb[a["lake"]] = [59, 164, 203]
    dy, dx = np.gradient(z, spacing)
    shade = np.clip(
        0.96 - 0.45 * (dx + dy) / np.sqrt(0.015 + dx * dx + dy * dy), 0.5, 1.3
    )
    shade[a["sea"] | a["lake"]] = 1
    grow = 1536 / min(z.shape)
    size = round(z.shape[1] * grow), round(z.shape[0] * grow)
    im = Image.fromarray(
        np.uint8(np.clip(rgb * shade[:, :, None], 0, 255))[::-1]
    ).resize(size, Image.Resampling.BICUBIC)
    d = ImageDraw.Draw(im)
    for i, j in zip(*np.where(a["river"] & (a["area"] >= 12e6 * (spacing / H) ** 2))):
        step = a["step"][i, j]
        y = round(step / 576)
        x = step - y * 576
        d.line(
            (j * 3 + 1, 1534 - i * 3, (j + x) * 3 + 1, 1534 - (i + y) * 3),
            fill="#15577c",
            width=1 + int(min(3, np.sqrt(a["q"][i, j] / 4e7))),
        )
    return im


def metrics(a):
    z = a["z"]
    land = ~(a["sea"] | a["lake"])
    slope = np.hypot(*np.gradient(z, H))
    return (
        z.max(),
        100 * a["sea"].mean(),
        100 * a["lake"].mean(),
        100 * (slope[land] < 0.025).mean(),
        100 * (slope[land] > 0.25).mean(),
        a["depth"].max(),
    )


TITLES = [
    "Relief initial",
    "Soulèvement et plis",
    "Incision des vallées",
    "Transport des sédiments",
    "Variation du niveau marin",
    "Massifs anciens et récents",
    "Volcans, glaciers et lacs",
]


def present(maps, layers, ref, variants, extra):
    print("stage peak_m sea_pct lake_pct gentle_lt2.5pct steep_gt25pct max_water_m")
    panels = {}
    import json

    stats = []
    for i, a in enumerate([*maps, ref, *variants]):
        print(i if i != 7 else "reference", *("%.4f" % m for m in metrics(a)))
        stats.append(
            f"Sommet {a['z'].max():.0f} m · Eau intérieure {a['lake'].mean() * 100:.2f} %".replace(
                ".", ","
            )
        )
        im = paint(a)
        im.save(OUT / f"landscape-{i}.png")
        panels[i] = im
    (OUT / "landscape-stats.json").write_text(json.dumps(stats))
    np.savez_compressed(
        OUT / "landscape-varied.npz",
        **variants[0],
        **{k: v[CORE] if k != "vent" else v - 32 for k, v in extra.items()},
    )
    ice = layers["ice"][CORE]
    print(
        "ice over 10m km2, max wear m, gross lava km2, sill cut max m",
        *(
            (ice > 10).sum() / 4,
            round(layers["wear"][CORE].max(), 2),
            (layers["lava"][CORE] > 0).sum() / 4,
            round(layers["outlet_cut"][CORE].max(), 2),
        ),
    )
    np.savez_compressed(
        OUT / "landscape-256.npz",
        **maps[-1],
        **{k: v[CORE] if k != "vent" else v - 32 for k, v in layers.items()},
    )
    img, d, label = sheet(1460, 917)
    label(30, 18, "Région 42    /    Évolution du relief", 32, bold=True)
    label(
        30,
        70,
        "256 × 256 km   •   Nord en haut   •   Maille de 500 m   •   Même échelle de couleurs   •   Les lacs sont en bleu clair",
        19,
    )
    for k, i in enumerate((7, 8)):
        x = 30 + k * 715
        label(
            x,
            115,
            ["Référence à 256 km", "Six étapes et résistance variable des roches"][k],
            22,
            "#ffce80",
            True,
        )
        img.paste(panels[i].resize((685, 685), Image.Resampling.LANCZOS), (x, 162))
    label(
        30,
        868,
        "La référence montre les dépressions remplies. La carte finale tient compte des pertes d’eau, des dépôts et du creusement des exutoires.",
        17,
    )
    img.save(OUT / "landscape-comparison.png")
    img, d, label = sheet(1420, 1110)
    label(
        25, 15, "Six essais sur les mêmes plaques    /    256 km de côté", 30, bold=True
    )
    for k in range(6):
        x = 25 + k % 3 * 465
        y = 82 + k // 3 * 505
        label(x, y, f"{k + 1}    {TITLES[k + 1]}", 20, "#ffce80", True)
        img.paste(
            panels[k + 1].resize((440, 440), Image.Resampling.LANCZOS), (x, y + 40)
        )
    img.save(OUT / "landscape-stages.png")


def varied(z, a):
    a = a.copy()
    x, y = a["x"], a["y"]
    # Variable erosion resistance along cross-cutting belts and inherited relief.
    a["rock"] = np.clip(
        a["rock"]
        + 0.43 * field(SEED, 83, x, y, 4600)
        + 0.20 * field(SEED, 84, x, y, 1800),
        0.19,
        1.8,
    )
    relief = field(SEED, 85, x, y, 11300) * 70 + field(SEED, 86, x, y, 5100) * 29
    z = z + a["taper"] * np.clip((z + 200) / 300, 0, 1) * relief
    return cold_cycle(age(z, a, 5), a, 8)


def main():
    from large_probe import run

    z, a = uplift()
    ref = run(SEED, 256000, H)
    maps = [snapshot(a["original"])]
    for stage in range(1, 6):
        state = age(z, a, stage)
        maps.append(snapshot(state))
    final, layers = cold_cycle(state, a)
    maps.append(snapshot(final, True))
    varied_z, extra = varied(z, a)
    variants = [snapshot(varied_z, True, key) for key in ("combined", "young")]
    present(maps, layers, ref, variants, extra)
    from landscape_gallery import make

    make()


if __name__ == "__main__":
    main()


def incision(z, level, idx, p, s, f, coeff, limit=28):
    h = (z - level).ravel().tolist()
    coef = coeff.ravel().tolist()
    n = z.shape[1]
    p, s, f = [a.tolist() for a in (p, s, f)]
    for i in idx[::-1].tolist():
        j, k, w = p[i], s[i], f[i]
        u = coef[i] * (1 - w) * (1 if abs(j - i) in (1, n) else 0.70710678)
        v = coef[i] * w * (1 if abs(k - i) in (1, n) else 0.70710678)
        h[i] -= min(
            limit,
            (u * max(0, h[i] - max(0, h[j])) + v * max(0, h[i] - max(0, h[k])))
            / (1 + u + v),
        )
    return z - level - np.array(h).reshape(z.shape)
