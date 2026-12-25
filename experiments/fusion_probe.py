"""One padded volcanic landscape, ice cycle, marine transport and basin refinement."""

import contextlib
import io
import numpy as np
from offline_probe import rainfall, interp, smooth, OUT
from relief_probe import relief, CORE, accumulate, N
from volcanic_world_probe import World, Ice, evolve, sheet
from lake_history_probe import network, evolve as lakes
from offline_probe import color
from PIL import Image, ImageDraw

CENTER = np.s_[32:-32, 32:-32]


def coarse(a):
    return a.reshape(192, 4, 192, 4).mean((1, 3))


class Domain:
    def __init__(self, seed, curved):
        src = {}
        self.fine, self.strain, self.resist = relief(seed, 0.6, src, curved)
        t = (np.arange(192) + 0.5) * 500 - 16000
        x, y = np.meshgrid(t, t)
        edge = np.minimum.reduce([x + 16000, y + 16000, 80000 - x, 80000 - y])
        taper = coarse(src["taper"])
        self.grid = (x, y, taper, edge, edge > 6000)
        history = [(up * coarse(src["scale"]), f) for up, f in src["history"]]
        self.target = coarse(self.fine)
        initial = self.target - history[-1][0] * taper
        self.fields = initial, src["continent"], history, src["guide"]

    @staticmethod
    def climate(z, sea, lake):
        rain = rainfall(np.where(sea, 0, z), sea)
        return rain, np.where(
            sea | lake,
            0,
            0.7 * np.maximum(0, rain - 0.02 * (23 - 0.0065 * np.maximum(z, 0))),
        )


class Volcano(World):
    def events(self, e, g, z):
        guides = {k: v[CENTER] if v.shape == z.shape else v for k, v in g.items()}
        for i, j, flow in super().events(e, guides, z[CENTER]):
            yield i + 32, j + 32, np.pad(flow, 32)

    def displacement(self, e):
        return np.pad(super().displacement(e), 32)


def couple(seed, curved):
    domain = Domain(seed, curved)
    v = Volcano(seed)
    ice = Ice((192, 192), 500)
    atlas = {}
    with contextlib.redirect_stdout(io.StringIO()):
        evolve(
            seed,
            dt=12.5,
            use_fetch=True,
            atlas_data=atlas,
            ice_model=ice,
            volcanism=v,
            domain=domain,
        )
    assert np.isclose(ice.ledger[0], ice.ledger[1:].sum())
    assert len(v.pulses) == 7
    return dict(
        base=domain.fine,
        delta=atlas["z"] - domain.target,
        strain=domain.strain,
        resist=domain.resist,
        ice=ice.peak,
        wear=ice.wear,
        lava=atlas["layers"][0],
        marine=atlas["gross_deposit"],
        vents=np.array([p[2:4] for p in v.pulses]),
        origins=np.array([p[1] for p in v.pulses]),
    )


def bend(z, sea, lake, idx, r, depth):
    # Only switch to a strictly lower dry neighbor in a near tie.
    h = (z + depth).ravel()
    dry = ~(sea | lake).ravel()
    distance = {
        i * z.shape[1] + j: np.hypot(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j
    }
    rec = r.tolist()
    run = [0] * len(rec)
    incoming = [0] * len(rec)
    for i in idx.tolist():
        j = rec[i]
        step = j - i
        length = run[i] + 1 if step == incoming[i] else 1
        if length >= 6 and dry[i] and dry[j] and h[i] > h[j]:
            options = [
                ((h[i] - h[i + d]) / distance[d], d)
                for d in distance
                if d != step and dry[i + d]
            ]
            if options:
                slope, d = max(options)
                if slope >= 0.83 * (h[i] - h[j]) / distance[step]:
                    j = i + d
                    r[i] = j
                    length = 1
        if length > run[j]:
            run[j] = length
            incoming[j] = j - i
    rank = np.full(len(r), len(r))
    rank[idx] = np.arange(len(idx))
    assert np.all(rank[r[idx]] > rank[idx])


def refine(seed, a, adjust_flow=False):
    adjust = bend if adjust_flow else None
    # Coarse surface change already includes tectonic history, displacement and lava.
    z = a["base"] + interp(a["delta"], N)
    for _ in range(3):
        sea, lake, idx, r, depth, area, q = accumulate(z, adjust)
        power = 0.85 * np.sqrt(area / 1e6) * (0.65 + 0.45 * a["strain"]) * a["resist"]
        power[lake] = 0
        coef = power.ravel().tolist()
        h = z.ravel().tolist()
        rec = r.tolist()
        for i in idx[::-1].tolist():
            j = rec[i]
            w = coef[i] * (1 if abs(j - i) in (1, N) else 0.70710678)
            h[i] -= max(0, h[i] - max(0, h[j])) * w / (1 + w)
        z = np.array(h).reshape(z.shape)
        z += 0.19 * (smooth(z) - z)
    sea, lake, idx, r, depth, area, q = accumulate(z, adjust)
    net = network(seed, (z, sea, lake, idx, r, depth, area, q))
    states, overflow, W, S = lakes(net, "combined")
    bed = z.copy()
    water = np.zeros_like(z)
    for k, b in enumerate(net[0]):
        floor, h, sill, deposit = states[k]
        g = b.cells
        bed.flat[g] = np.maximum(bed.flat[g], floor)
        water.flat[g] = np.maximum(0, h - bed.flat[g])
    assert np.isclose((bed - z).sum() * 125**2, S[3], rtol=1e-8)
    assert np.isclose(water.sum() * 125**2, W[5], rtol=1e-8)
    river = (area >= 5e6) & ~(sea | lake) & (q > 0)
    return dict(
        z=bed[CORE],
        sea=sea[CORE],
        lake=water[CORE] > 1.5,
        wet=((water > 0.01) & (water <= 1.5))[CORE],
        depth=water[CORE],
        river=river[CORE],
        q=q[CORE],
        step=(r - np.arange(r.size)).reshape(z.shape)[CORE],
        ice=a["ice"][CENTER],
        wear=a["wear"][CENTER],
        basalt=a["lava"][CENTER],
        marine=a["marine"][CENTER],
        vents=a["vents"],
        origins=a["origins"],
        initial_lake=lake[CORE],
    )


def map_image(a):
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
    hi = np.asarray(
        Image.fromarray(z[::-1].astype("f")).resize(
            (1536, 1536), Image.Resampling.BICUBIC
        )
    )
    dy, dx = np.gradient(hi, 125 / 3)
    shade = np.clip(
        0.96 - 0.45 * (dx + dy) / np.sqrt(0.055 + dx**2 + dy**2), 0.46, 1.34
    )
    rgb = np.where(a["sea"][:, :, None], sea, land)
    rgb[a["lake"]] = color(
        a["depth"], [0, 50, 180], [(95, 199, 217), (39, 159, 199), (27, 115, 171)]
    )[a["lake"]]
    rgb[a["wet"]] = [92, 159, 142]
    water = a["sea"] | a["lake"]
    shade = np.where(
        water[::-1].repeat(3, 0).repeat(3, 1), 0.96 + 0.12 * (shade - 0.96), shade
    )
    img = Image.fromarray(np.uint8(rgb[::-1])).resize(
        (1536, 1536), Image.Resampling.BICUBIC
    )
    img = Image.fromarray(
        np.uint8(np.clip(np.asarray(img) * shade[:, :, None], 0, 255))
    )
    d = ImageDraw.Draw(img)
    for i, j in zip(*np.where(a["river"])):
        step = a["step"][i, j]
        di = round(step / N)
        dj = step - di * N
        assert abs(di) <= 1 and abs(dj) <= 1
        x, y = 3 * j + 1, 1534 - 3 * i
        d.line(
            (x, y, x + dj * 3, y - di * 3),
            fill="#16638b",
            width=1 + int(min(4, (a["q"][i, j] / 7e6) ** 0.5)),
        )
    return img.resize((1024, 1024), Image.Resampling.LANCZOS)


def measures(a):
    # Axial/diagonal bias in coastline normals at ~1 km scale.
    z = a["z"]
    for _ in range(12):
        z = smooth(z)
    dy, dx = np.gradient(z)
    sea = a["sea"]
    coast = np.zeros_like(sea)
    for axis in (0, 1):
        for d in (-1, 1):
            coast |= np.roll(sea, d, axis) & ~sea
    coast[[0, -1]] = False
    coast[:, [0, -1]] = False
    theta = np.arctan2(dy[coast], dx[coast])
    bias = np.cos(8 * theta).mean()
    length = 0
    for i, j in zip(*np.where(a["river"])):
        step = a["step"][i, j]
        di = round(step / N)
        dj = step - di * N
        count = 0
        while (
            0 <= i < 512
            and 0 <= j < 512
            and a["river"][i, j]
            and a["step"][i, j] == step
        ):
            count += 1
            i += di
            j += dj
        length = max(length, count * np.hypot(di, dj) * 0.125)
    return (
        bias,
        length,
        sea.mean() * 100,
        a["initial_lake"].sum() / 64,
        a["lake"].sum() / 64,
        a["z"].max(),
        (a["ice"] > 10).sum() / 4,
        a["wear"].max(),
        (a["basalt"] > 0).sum() / 4,
    )


def diagnostic(a, img):
    result, d, label = sheet(1460, 865)
    label(30, 18, "Région volcanique    /    64 × 64 km", 32, bold=True)
    label(
        30,
        71,
        "Altitude après dégel   •   Nord en haut   •   Relief et lacs à 125 m   •   Glace et volcanisme à 500 m",
        19,
    )
    size = 706
    result.paste(img.resize((size, size), Image.Resampling.LANCZOS), (30, 115))
    # Keep the unmarked map available for direct inspection.
    for ij, kind in zip(a["vents"], a["origins"]):
        y, x = ij
        x = 30 + (x + 0.5) * size / 128
        y = 115 + size - (y + 0.5) * size / 128
        if kind == "arc":
            d.polygon(
                [(x, y - 9), (x + 8, y + 7), (x - 8, y + 7)],
                fill="#ff7542",
                outline="black",
            )
        else:
            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ffe873", outline="black")
    label(30, 831, "▲   Volcan de subduction", 16, "#ff9569")
    label(284, 831, "●   Point chaud", 16, "#ffe873")
    label(508, 831, "Bleu clair   /   Lacs", 16, "#88dcff")
    for k, (title, v, high, col, legend) in enumerate(
        [
            ("Glace maximale", a["ice"], 300, [204, 244, 255], "Équivalent en eau"),
            (
                "Érosion glaciaire",
                a["wear"],
                45,
                [106, 239, 231],
                "Roche et sédiments retirés",
            ),
            (
                "Basalte préservé",
                a["basalt"],
                350,
                [255, 146, 69],
                "Coulées encore en place",
            ),
            (
                "Bassins et lacs",
                a["initial_lake"] * 0.45 + a["lake"] * 0.55,
                1,
                [93, 214, 255],
                "Bleu vif   /   Eau > 1,5 m",
            ),
        ]
    ):
        x = 770 + (k % 2) * 345
        y = 105 + (k // 2) * 375
        label(x, y, title, 20, "#ffce80", True)
        gray = np.asarray(img.resize((310, 310)).convert("L")) * 0.35
        intensity = np.asarray(
            Image.fromarray(np.float32(np.clip(v / high, 0, 1) ** 0.55)[::-1]).resize(
                (310, 310), Image.Resampling.BILINEAR
            )
        )[:, :, None]
        rgb = (gray[:, :, None] + [0, 12, 24]) * (1 - intensity) + intensity * col
        result.paste(Image.fromarray(np.uint8(rgb)), (x, y + 32))
        label(x, y + 345, legend, 16)
    return result


def finish(data):
    print(
        "seed version coast_cos8 longest_D8_km sea_pct basin_km2 lake_km2 peak_m ice10_km2 max_abrasion_m basalt_km2"
    )
    for (seed, mode), a in sorted(data.items()):
        print(seed, mode, *("%.4f" % v for v in measures(a)))
        img = map_image(a)
        img.save(OUT / f"fusion-{seed}-{mode}.png")
        if mode == 3:
            diagnostic(a, img).save(OUT / f"fusion-{seed}-layers.png")
            np.savez_compressed(OUT / f"fusion-{seed}.npz", **a)


def pair(task):
    seed, mode = task
    a = couple(seed, mode)
    out = {(seed, mode): refine(seed, a)}
    if mode == 2:
        out[seed, 3] = refine(seed, a, True)
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=3) as pool:
        data = {}
        for row in pool.map(pair, [(s, m) for s in (7, 42, 137) for m in (0, 1, 2)]):
            data.update(row)
    finish(data)
