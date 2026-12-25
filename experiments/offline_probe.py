"""Small offline terrain diagnostic. NumPy and Pillow only. Southwest origin."""

import heapq
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W = 64000
OUT = Path(__file__).parent


def grid(n):
    v = (np.arange(n) + 0.5) * W / n
    return np.meshgrid(v, v)


def smooth(z):
    for axis in (0, 1):
        a = np.moveaxis(z, axis, 0)
        b = np.pad(a, ((1, 1), (0, 0)), mode="edge")
        z = np.moveaxis((b[:-2] + 2 * b[1:-1] + b[2:]) / 4, 0, axis)
    return z


def interp(z, n):
    if len(z) == n:
        return z
    x = (np.arange(n) + 0.5) * len(z) / n - 0.5
    i = np.floor(x).astype(int)
    t = x - i
    for _ in range(2):
        z = (
            (1 - t) * z[:, i.clip(0, z.shape[1] - 1)]
            + t * z[:, (i + 1).clip(0, z.shape[1] - 1)]
        ).T
    return z


def noise(seed, key, x, y, spacing):
    a = np.random.default_rng([seed, key]).uniform(-1, 1, (20, 20))
    i, j = (x // spacing).astype(int), (y // spacing).astype(int)
    tx, ty = x / spacing - i, y / spacing - j
    tx, ty = tx * tx * (3 - 2 * tx), ty * ty * (3 - 2 * ty)
    return (1 - ty) * ((1 - tx) * a[j, i] + tx * a[j, i + 1]) + ty * (
        (1 - tx) * a[j + 1, i] + tx * a[j + 1, i + 1]
    )


def continents(seed, p, size, masses):
    """Group plates into landmasses kept apart by oceanic plates.

    Returns which plates carry continental crust. masses is the number of large
    groups. A few lone plates become islands or fragments.
    """
    rng = np.random.default_rng([seed, 171])
    y, x = np.mgrid[0.5:64, 0.5:64] / 64
    spots = np.stack([x.ravel(), y.ravel()], 1) * size
    owner = ((spots[:, None] - p) ** 2).sum(2).argmin(1)
    area = np.bincount(owner, minlength=len(p)) / len(owner)
    grid = owner.reshape(64, 64)
    touch = np.zeros((len(p), len(p)), bool)
    for a, b in ((grid[1:], grid[:-1]), (grid[:, 1:], grid[:, :-1])):
        touch[a, b] = touch[b, a] = True
    np.fill_diagonal(touch, False)
    # Plates centred near the frame stay under the sea when others can serve.
    rim = np.clip(np.minimum(p, size - p).min(1) / 110000, 0.15, 1)
    group = np.full(len(p), -1)
    # Nuclei far apart, so that the masses can grow between them.
    first = rng.choice(len(p), p=rim**3 / (rim**3).sum())
    group[first] = 0
    for k in range(1, masses):
        gap = np.sqrt(((p[:, None] - p[group >= 0]) ** 2).sum(2)).min(1)
        group[np.argmax(gap * rim)] = k
    share = rng.uniform(0.6, 1.4, masses)
    share /= share.sum()
    while area[group >= 0].sum() < 0.52:
        filled = np.array([area[group == k].sum() for k in range(masses)]) / share
        for k in np.argsort(filled):
            free = (group < 0) & touch[group == k].any(0)
            other = (group >= 0) & (group != k)
            # A bridge to another mass is a last resort.
            score = rim * rng.uniform(0.5, 1, len(p)) * np.where(touch[:, other].any(1), 0.2, 1)
            score = np.where(free, score, -1)
            if score.max() > 0.12 or (k == np.argsort(filled)[-1] and score.max() > 0):
                group[score.argmax()] = k
                break
        else:
            break
    return group >= 0


def structure(
    seed, warp=800, history=None, coordinates=None, tectonics=None, width=W, provinces=6,
    height=None,
    landmasses=None,
):
    rng = np.random.default_rng(seed)
    p = []
    far = np.array([width, height or width]) - 1000
    # Few candidates leave plates of very uneven size.
    tries = 16 if landmasses is None else 3
    for _ in range(provinces):
        candidates = rng.uniform(1000, far, (tries, 2))
        idx = (
            0 if not p else np.argmax(((candidates[:, None, :] - p) ** 2).sum(2).min(1))
        )
        p.append(candidates[idx])
    p = np.array(p)
    land = rng.random(provinces) < 0.65
    land[:2] = True, False
    if landmasses is not None:
        land = continents(seed, p, far + 1000, landmasses)
    age = rng.random(provinces)
    # Old low shields, plains and high plateaus side by side.
    stand = np.full(provinces, 400.0)
    if landmasses is not None:
        stand = 150 + 650 * np.random.default_rng([seed, 172]).random(provinces) ** 1.3
    theta = rng.uniform(0, 2 * np.pi, provinces)
    v = np.stack([np.cos(theta), np.sin(theta)], 1)
    x, y = grid(128)
    xy = np.stack(
        [x + warp * noise(seed, 1, x, y, 8000), y + warp * noise(seed, 2, x, y, 8000)],
        2,
    )
    if coordinates is not None:
        xy = coordinates
        x = xy[..., 0]
    uplift = np.zeros_like(x)
    fracture = np.zeros_like(x)
    for epoch in range(9):
        if epoch:
            p += 250 * v
            v[(p < 1000) | (p > far)] *= -1
            p = np.where(
                p < 1000,
                2000 - p,
                np.where(p > far, 2 * far - p, p),
            )
        dist = np.linalg.norm(xy[:, :, None, :] - p, axis=-1)
        first, second = np.argsort(dist, axis=2, kind="stable").transpose(2, 0, 1)[:2]
        if epoch == 0:
            initial = smooth(
                smooth(np.where(land[first], stand[first], -720 - 300 * age[first]))
            )
            continental = land[first]
            continue
        i, j = np.minimum(first, second), np.maximum(first, second)
        delta = p[j] - p[i]
        normal = delta / np.linalg.norm(delta, axis=2, keepdims=True)
        d = ((xy - (p[i] + p[j]) / 2) * normal).sum(2)
        dv = (v[i] - v[j]) / 2
        c = (dv * normal).sum(2)
        shear = abs(dv[:, :, 0] * normal[:, :, 1] - dv[:, :, 1] * normal[:, :, 0])

        def belt(offset):
            return np.maximum(0, 1 - abs(d - offset) / 3000) ** 2

        b = belt(0)
        both = land[i] & land[j]
        overriding = np.where(land[i] | (~land[j] & (age[i] < age[j])), -3000, 3000)
        if tectonics is not None:
            valid = (~both) & (c > 0)
            arc = valid & (np.abs(d - overriding) <= 500) & (d * overriding > 0)
            tectonics[epoch] = dict(
                owner=first,
                normal=normal if epoch == 8 else None,
                continental=land.copy(),
                motion=v.copy(),
                arc=arc,
                score=np.where(arc, c * belt(overriding), 0),
                convergence=c,
                trench=valid & (abs(d) < 375),
                offset=d,
                overriding=np.where(overriding < 0, i, j),
                descending=np.where(overriding < 0, j, i),
                interior=np.partition(dist, 1, axis=-1)[:, :, 1] - dist.min(axis=-1),
            )
        convergence = np.where(both, 150 * b, -90 * b + 100 * belt(overriding))
        divergence = np.where(
            land[first], -65 * b + 20 * (belt(-2000) + belt(2000)), 40 * b
        )
        shift = (
            np.maximum(c, 0) * (convergence + 15 * b * np.sin(2 * np.pi * d / 4000))
            + np.maximum(-c, 0) * divergence
        )
        uplift += smooth(shift + np.where(d >= 0, 15, -15) * b * shear)
        fracture = np.clip(0.95 * fracture + 0.2 * b * (abs(c) + shear), 0, 1)
        if history is not None:
            history.append((uplift.copy(), fracture.copy()))
    return initial, continental, uplift, fracture


def datum(z, fraction, margin):
    a = np.sort(z[~margin])
    n = round(fraction * z.size)
    level = (a[-n] + a[-n - 1]) / 2
    return z - level, level


def relief(seed, n, fields, blend=1000, contrast=1):
    broad, land, up, f = fields
    x, y = grid(n)
    z = (
        contrast * interp(broad, n)
        + 450 * noise(seed, 3, x, y, 18000)
        + 120 * noise(seed, 4, x, y, 4000)
    )
    edge = np.minimum.reduce([x, y, W - x, W - y])
    t = np.clip((edge - 1000) / blend, 0, 1)
    t = t * t * (3 - 2 * t)
    z, level = datum(t * z + (1 - t) * (z.min() - 100), 0.55, edge < 1000)
    assert (z > 0).sum() == round(0.55 * z.size)
    continent = land.repeat(n // 128, 0).repeat(n // 128, 1)
    return (
        z,
        t * interp(up, n),
        np.where(continent, 0.09, 0.06) * (1 + interp(f, n)),
        level,
    )


def rainfall(z, sea, spacing=500):
    vapor = np.zeros(len(z))
    condensate = vapor.copy()
    recharge = vapor.copy()
    rain = np.zeros_like(z)
    prev = vapor.copy()
    for col in range(z.shape[1]):
        water = sea[:, col]
        recharge += np.where(water, 40000 - vapor, 0)
        vapor = np.where(water, 40000, vapor)
        h = np.where(water, 0, z[:, col])
        back = np.where(water, 0, vapor * (1 - np.exp(-spacing / 80000)))
        vapor -= back
        cloud = np.where(
            water, 0, vapor * (1 - np.exp(-np.maximum(h - prev, 0) / 1200))
        )
        vapor -= cloud
        condensate += cloud
        release = condensate * (1 - np.exp(-spacing / 8000))
        condensate -= release
        rain[:, col] = (back + release) / spacing
        prev = h
    assert np.allclose(
        recharge, spacing * rain.sum(1) + vapor + condensate, atol=1e-8, rtol=1e-12
    )
    return rain


def route(z):
    n = z.shape[1]
    raw = z.ravel().tolist()
    border = np.ones_like(z, dtype=bool)
    border[1:-1, 1:-1] = False
    seen = border.ravel().tolist()
    assert z[border].max() <= 0
    heap = [(0, int(i)) for i in np.flatnonzero(border)]
    offsets = (-n - 1, -n, -n + 1, -1, 1, n - 1, n, n + 1)
    rec = [-1] * z.size
    fill = [0.0] * z.size
    order = []
    while heap:
        h, i = heapq.heappop(heap)
        order.append(i)
        for step in offsets:
            k = i + step
            if 0 <= k < len(raw) and not seen[k]:
                seen[k] = True
                rec[k] = i
                fill[k] = max(h, raw[k])
                heapq.heappush(heap, (fill[k], k))
    assert len(order) == z.size
    fill = np.array(fill).reshape(z.shape)
    sea = fill == 0
    lake = (~sea) & (fill > z)
    slope = np.zeros_like(z)
    rec = np.array(rec).reshape(z.shape)
    ids = np.arange(z.size).reshape(z.shape)
    for dy, dx in [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]:
        drop = (fill - np.roll(fill, (-dy, -dx), (0, 1))) / np.hypot(dx, dy)
        better = drop > slope
        rec[better] = ids[better] + dy * n + dx
        slope = np.maximum(slope, drop)
    rec[sea] = -1
    order = np.array(order)
    idx = order[~sea.ravel()[order]][::-1]
    rank = np.empty(z.size, int)
    rank[order] = np.arange(z.size)
    r = rec.ravel()
    assert (r[idx] >= 0).all() and (rank[r[idx]] < rank[idx]).all()
    return sea, lake, idx, r, np.where(lake, fill - z, 0)


def climate(z, sea, lake):
    stride = len(z) // 128

    def avg(a):
        return a.reshape(128, stride, 128, stride).mean((1, 3))

    rain = rainfall(avg(np.where(sea, 0, z)), avg(sea) >= 0.5)
    rain = rain.repeat(stride, 0).repeat(stride, 1)
    evap = np.maximum(0, 0.02 * (23 - 0.0065 * np.maximum(z, 0)))
    return rain, np.where(sea | lake, 0, 0.7 * np.maximum(0, rain - evap))


def trial(
    z,
    k,
    sea,
    lake,
    idx,
    r,
    runoff,
    limit=None,
    dt=25,
    cover=None,
    layer=None,
    depth=None,
    outlet=None,
    spacing=None,
):
    n = len(z)
    h = W / n if spacing is None else spacing
    area = h * h
    if limit is None:
        limit = 0.02 * h
    dry = ~(sea | lake)
    q = (runoff * area).ravel().tolist()
    count = dry.ravel().astype(int).tolist()
    receiver = r.tolist()
    cells = idx.tolist()
    for i in cells:
        j = receiver[i]
        count[j] += count[i]
        q[j] += q[i]
    q = np.array(q)
    assert np.isclose(q[sea.ravel()].sum(), runoff.sum() * area, rtol=1e-11)
    assert np.array(count)[sea.ravel()].sum() == dry.sum()
    step = abs(idx - r[idx])
    length = h * np.where((step == 1) | (step == n), 1, np.sqrt(2))
    drop = np.maximum(0, z.ravel()[idx] - z.ravel()[r[idx]])
    f = np.sqrt(q[idx] / 500000) * drop / length
    f[lake.ravel()[idx]] = 0
    cap = (100000 * dt * f / area).tolist()
    cut = np.minimum.reduce(
        [k.ravel()[idx] * dt * f, drop / 2, np.full_like(f, limit)]
    ).tolist()
    if layer is not None:
        cut = np.minimum(cut, layer.ravel()[idx]).tolist()
    available = cover.ravel().tolist() if cover is not None else [0.1] * z.size
    room = (
        np.where(lake, np.minimum(depth, limit), limit).ravel().tolist()
        if depth is not None
        else [limit] * z.size
    )
    stock = [0.0] * z.size
    erosion = np.zeros(z.size)
    deposit = np.zeros(z.size)
    for t, i in enumerate(cells):
        demand = cap[t] - stock[i]
        if demand > 0:
            loose = min(available[i], demand, limit)
            erosion[i] = loose + min(demand - loose, cut[t], limit - loose)
        else:
            deposit[i] = min(-demand, room[i])
        stock[receiver[i]] += stock[i] + erosion[i] - deposit[i]
    if outlet is not None:
        outlet[:] = np.where(sea, np.array(stock).reshape(z.shape) * area, 0)
    export = np.array(stock)[sea.ravel()].sum()
    assert np.isclose(erosion.sum(), deposit.sum() + export, rtol=1e-10)
    channel = (np.array(count)[idx] * area >= 5e6) & dry.ravel()[idx]
    mask = np.zeros(z.size, bool)
    mask[idx[channel]] = True
    wet = length[channel & (q[idx] > 0)].sum() / 1000
    return (
        mask.reshape(z.shape),
        q.reshape(z.shape),
        length[channel].sum() / 1000,
        wet,
        erosion.reshape(z.shape),
        deposit.reshape(z.shape),
        export * area,
    )


def color(a, values, colors):
    return np.stack([np.interp(a, values, c) for c in zip(*colors)], 2)


def maps(z, up, sea, lake, rain, mask, q, h, change):
    dy, dx = np.gradient(z, h)
    shade = np.clip(
        0.91 + 0.72 * (dy - dx) / np.sqrt(1 + dx * dx + dy * dy), 0.48, 1.34
    )
    base = color(
        z,
        [0, 100, 350, 650, 950, 1400],
        [
            (92, 144, 107),
            (135, 167, 108),
            (202, 193, 128),
            (183, 138, 88),
            (156, 133, 117),
            (250, 248, 241),
        ],
    )
    water = color(z, [-1500, -500, 0], [(14, 37, 62), (26, 74, 108), (74, 150, 167)])
    relief = np.where(sea[:, :, None], water, base * shade[:, :, None])
    relief[lake] = [86, 193, 219]
    relief[mask & (q > 0)] = [20, 95, 156]
    tect = color(up, [-500, 0, 500], [(45, 115, 195), (237, 235, 219), (179, 51, 26)])
    climate = color(
        rain,
        [0, 0.5, 1.5, 3],
        [(190, 119, 61), (245, 227, 175), (69, 172, 171), (18, 58, 121)],
    )
    process = color(
        change, [-1, 0, 1], [(177, 50, 24), (227, 224, 210), (25, 114, 142)]
    )
    for a in (climate, process):
        a[sea] = [24, 50, 71]
    return [
        np.clip(a[::-1], 0, 255).astype("uint8")
        for a in (relief, tect, climate, process)
    ]


def atlas(rows, comparison=False):
    im = Image.new("RGB", (1740, 1460), "#101e2b")
    d = ImageDraw.Draw(im)

    def label(x, y, t, size=19, ink="#edf2ec"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default()
        d.text((x, y), t, font=font, fill=ink)

    if comparison:
        label(32, 18, "Coastal relief   /   Cumulative parameter changes", 32)
        label(
            33,
            65,
            "64 km square   •   North up   •   250 m cells   •   Each column keeps the changes to its left   •   Datum reset per variant",
            18,
            "#afc9ce",
        )
        for col, name in enumerate(
            [
                "Baseline",
                "5 km coastal blend",
                "45% crust relief",
                "2.4 km boundary warp",
            ]
        ):
            label(34 + 427 * col, 109, name, 21)
    else:
        label(32, 18, "Offline geology   /   Three regional trials", 32)
        label(
            33,
            65,
            "64 km square   •   North up   •   125 m cells   •   Eight deformation epochs   •   One 25-year transport trial",
            18,
            "#afc9ce",
        )
        for col, name in enumerate(
            [
                "Relief and active channels",
                "Vertical displacement",
                "Annual rainfall",
                "Deposition minus removal",
            ]
        ):
            label(34 + 427 * col, 109, name, 21)
    for row, (seed, panels) in enumerate(rows):
        for col, a in enumerate(panels):
            x, y = 34 + 427 * col, 150 + 422 * row
            im.paste(
                Image.fromarray(a).resize((405, 405), Image.Resampling.LANCZOS), (x, y)
            )
            if col == 0:
                d.rectangle((x, y, x + 105, y + 30), fill="#101e2b")
                label(x + 7, y + 3, "Seed " + str(seed), 17)
    if comparison:
        label(
            34,
            1416,
            "Deep blue   /   Ocean and rivers               Cyan   /   Lakes               Green to white   /   0 to 1,400 m and above",
            17,
            "#c7dedf",
        )
        im.save(OUT / "offline_variants.png")
        return
    for i, legend in enumerate(
        [
            "Blue rivers   /   Cyan lakes",
            "Blue -500 m   /   Red +500 m",
            "Tan 0   /   Blue 3 m per year",
            "Red -1 m   /   Teal +1 m",
        ]
    ):
        label(34 + 427 * i, 1416, legend, 17, "#c7dedf")
    im.save(OUT / "offline_atlas.png")


def fixtures():
    z = np.full((5, 5), -10.0)
    z[1:-1, 1:-1] = [[9, 8, 7], [6, 0, 5], [4, 3, 2]]
    for fraction in (0.32, 0.30):
        a, b = datum(z, fraction, z == -10)
        ocean, lake, *_ = route(a)
        assert (
            b == 1
            and (a > 0).sum() == 8
            and ocean.sum() == 16
            and lake.sum() == 1
            and a[::-1][3, 1] == 8
        )
    z[2, 2] = 2
    a, b = datum(z, 0.32, z == -10)
    assert b == 2 and route(a)[0].sum() == 18
    x = np.arange(163)
    ridge = np.maximum(0, 1000 - 12.5 * abs(x - 81))[None, :]
    sea = ridge == 0
    rain = rainfall(ridge, sea)
    east = rainfall(ridge[:, ::-1], sea[:, ::-1])[:, ::-1]
    assert (
        np.allclose(rain, east[:, ::-1])
        and east[0, 2:81].mean() < east[0, 82:-2].mean()
    )
    print(
        "ridge windward and lee mean m/year %.4f %.4f"
        % (rain[0, 2:81].mean(), rain[0, 82:-2].mean())
    )
    assert rain[0, 2:81].mean() > rain[0, 82:-2].mean()


def run(seed, n, fields):
    h = W / n
    initial, up, k, level = relief(seed, n, fields)
    z = initial + up
    sea, lake, idx, r, depth = route(z)
    rain, runoff = climate(z, sea, lake)
    dry = ~(sea | lake)
    mask, q, total, wet, er, dep, export = trial(z, k, sea, lake, idx, r, runoff)
    fixed = trial(z, k, sea, lake, idx, r, runoff, 2.5) if n == 256 else None
    original = route(initial)
    print(
        seed,
        n,
        "initial_lake_pct %.2f final_depth_p95_m %.2f max_m %.2f fixed_limit_eroded_m3 %.1f"
        % (
            100 * original[1].mean(),
            np.percentile(depth[lake], 95),
            depth.max(),
            (er if fixed is None else fixed[4]).sum() * h * h,
        ),
    )
    uniform = trial(z, k, sea, lake, idx, r, 0.5 * dry)
    x, y = grid(n)
    edge = np.minimum.reduce([x, y, W - x, W - y]) < 2000
    slope = np.hypot(*np.gradient(z, h))
    print(
        seed,
        int(h),
        "datum %.2f positive_pct %.2f dry_pct %.2f lake_pct %.2f elevation_m %.1f..%.1f uplift_m %.1f..%.1f"
        % (
            level,
            100 * (z > 0).mean(),
            100 * dry.mean(),
            100 * lake.mean(),
            z[dry].min(),
            z[dry].max(),
            up.min(),
            up.max(),
        ),
    )
    print(
        "  runoff_positive_pct %.2f channel_km %.2f active_km %.2f slope_p95_inside %.3f margin %.3f"
        % (
            100 * (runoff > 0).sum() / dry.sum(),
            total,
            wet,
            np.percentile(slope[dry & ~edge], 95),
            np.percentile(slope[dry & edge], 95) if (dry & edge).any() else -1,
        )
    )
    print(
        "  trial_m3 eroded %.1f retained %.1f exported %.1f uniform_eroded %.1f bare_pct %.2f"
        % (
            er.sum() * h * h,
            dep.sum() * h * h,
            export,
            uniform[4].sum() * h * h,
            100 * (er >= 0.1).sum() / dry.sum(),
        )
    )
    return (
        dry,
        total,
        wet,
        maps(z, up, sea, lake, rain, mask, q, h, dep - er) if n == 512 else None,
    )


def compare(seed, fields):
    panels = []
    warped = structure(seed, 2400)
    for name, f, blend, contrast in [
        ("base", fields, 1000, 1),
        ("blend", fields, 5000, 1),
        ("contrast", fields, 5000, 0.45),
        ("warp", warped, 5000, 0.45),
    ]:
        initial, up, k, _ = relief(seed, 256, f, blend, contrast)
        z = initial + up
        sea, lake, idx, r, depth = route(z)
        rain, runoff = climate(z, sea, lake)
        mask, q, total, wet, er, dep, export = trial(z, k, sea, lake, idx, r, runoff)
        x, y = grid(256)
        edge = np.minimum.reduce([x, y, W - x, W - y]) < 6000
        slope = np.hypot(*np.gradient(z, 250))
        dry = ~(sea | lake)
        print(
            seed,
            name,
            "dry_pct %.2f lake_pct %.2f edge6_p95 %.3f interior_p95 %.3f active_km %.1f export_Mm3 %.2f"
            % (
                100 * dry.mean(),
                100 * lake.mean(),
                np.percentile(slope[edge & dry], 95),
                np.percentile(slope[dry & ~edge], 95),
                wet,
                export / 1e6,
            ),
        )
        panels.append(maps(z, up, sea, lake, rain, mask, q, 250, dep - er)[0])
    return panels


if __name__ == "__main__":
    fixtures()
    rows = []
    for seed in (7, 42, 137):
        fields = structure(seed)
        coarse = run(seed, 256, fields)
        fine = run(seed, 512, fields)
        print(
            "  dry mask disagreement_pct %.3f channel_change_pct %+.2f active_change_pct %+.2f"
            % (
                100 * (fine[0] != coarse[0].repeat(2, 0).repeat(2, 1)).mean(),
                100 * (fine[1] / coarse[1] - 1),
                100 * (fine[2] / coarse[2] - 1),
            )
        )
        rows.append((seed, fine[3]))
    atlas(rows)
    atlas([(s, compare(s, structure(s))) for s in (7, 42, 137)], True)
