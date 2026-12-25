"""Facet-based runoff and incision on the padded volcanic landscapes."""

import numpy as np
from offline_probe import route, interp, rainfall, smooth, OUT
from fusion_probe import CORE, N, network, lakes, map_image, sheet, couple
from PIL import Image, ImageDraw


def facets(fill, r, land):
    # For each triangular facet the steepest vector is (u,v) in its local
    # cardinal and transverse axes. Interior vectors satisfy 0<v<u.
    n = fill.shape[1]
    ids = np.arange(fill.size).reshape(fill.shape)
    primary = r.reshape(fill.shape).copy()
    secondary = primary.copy()
    fraction = np.zeros_like(fill, float)
    best = np.zeros_like(fraction)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                s = (fill - np.roll(fill, (-dy, -dx), (0, 1))) / np.hypot(dx, dy)
                best = np.maximum(best, s)
    for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
        side = np.roll(fill, (-dy, -dx), (0, 1))
        u = fill - side
        for sign in (-1, 1):
            i, j = dy + sign * dx, dx - sign * dy
            v = side - np.roll(fill, (-i, -j), (0, 1))
            mag = np.hypot(u, v)
            use = land & (u > v) & (v > 0) & (mag > best)
            best[use] = mag[use]
            primary[use] = ids[use] + dy * n + dx
            secondary[use] = ids[use] + i * n + j
            fraction[use] = v[use] / u[use]
    return primary.ravel(), secondary.ravel(), fraction.ravel()


def flow(z, threshold, limit=0, spacing=125, *, routing=None, runoff=None, retain=None):
    stride = max(1, 500 // spacing)
    n, m = z.shape[0] // stride, z.shape[1] // stride
    assert stride * spacing == max(spacing, 500) and (n * stride, m * stride) == z.shape
    sea, lake, idx, r, depth = route(z) if routing is None else routing
    land = ~(sea | lake)
    if limit == -1:
        from fusion_probe import bend

        bend(z, sea, lake, idx, r, depth)
        limit = 0
    p, s, f = facets(np.maximum(z + depth, 0), r, land)
    rank = np.full(z.size, z.size)
    rank[idx] = np.arange(len(idx))
    assert np.all(rank[p[idx]] > rank[idx]) and np.all(rank[s[idx]] > rank[idx])

    def avg(a):
        return a.reshape(n, stride, m, stride).mean((1, 3))

    if runoff is None:
        rain = (
            rainfall(avg(np.where(sea, 0, z)), avg(sea) >= 0.5, max(500, spacing))
            .repeat(stride, 0)
            .repeat(stride, 1)
        )
        local = (
            np.where(land, 0.7 * np.maximum(0, rain - 0.02 * (23 - 0.0065 * z)), 0)
            * spacing**2
        )
    else:
        local = runoff * spacing**2
    retained = 0.0
    q = local.ravel().tolist()
    direct = q.copy()
    count = land.ravel().astype(float).tolist()
    p, s, f, r = [a.tolist() for a in (p, s, f, r)]
    wet = lake.ravel().tolist()
    locked = wet.copy()
    if limit:
        h = np.maximum(z + depth, 0).ravel().tolist()
        distances = {
            i * z.shape[1] + j: float(np.hypot(i, j))
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if i or j
        }
        dry = land.ravel().tolist()
        incoming = [0] * len(r)
        run = [0] * len(r)
        largest = [0.0] * len(r)
    for i in idx.tolist():
        # One outlet for every basin and for the downstream path of each spill.
        if locked[i] or count[i] >= threshold:
            p[i] = s[i] = r[i]
            f[i] = 0.0
        if limit and count[i] >= threshold and not locked[i]:
            d = r[i] - i
            streak = run[i] + 1 if d == incoming[i] else 1
            if streak >= limit and dry[r[i]] and h[i] > h[r[i]]:
                # Permit a small deviation only on a dry downhill face.
                options = [
                    ((h[i] - h[i + t]) / distances[t], t)
                    for t in distances
                    if t != d and dry[i + t]
                ]
                if options:
                    grade, t = max(options)
                    if grade >= 0.76 * (h[i] - h[r[i]]) / distances[d]:
                        d = t
                        p[i] = s[i] = i + t
                        streak = 1
            if count[i] > largest[p[i]]:
                incoming[p[i]] = d
                run[p[i]] = streak
                largest[p[i]] = count[i]
        j, k, w = p[i], s[i], f[i]
        if locked[i]:
            locked[j] = True
        if w > 0.5:
            j, k, w = k, j, 1 - w
            p[i], s[i], f[i] = j, k, w
        if retain is not None and wet[i]:
            loss = retain(i, q[i])
            assert 0 <= loss <= q[i]
            q[i] -= loss
            retained += loss
        count[j] += count[i] * (1 - w)
        q[j] += q[i] * (1 - w)
        if not wet[i]:
            direct[j] += direct[i] * (1 - w)
        if w:
            count[k] += count[i] * w
            q[k] += q[i] * w
            direct[k] += direct[i] * w
    q = np.array(q).reshape(z.shape)
    direct = np.array(direct).reshape(z.shape)
    area = np.array(count).reshape(z.shape) * spacing**2
    assert np.isclose(q[sea].sum() + retained, local.sum(), rtol=1e-11)
    assert np.isclose(direct[~land].sum(), local.sum(), rtol=1e-11)
    assert np.isclose(area[sea].sum(), land.sum() * spacing**2, rtol=1e-11)
    return (
        (sea, lake, idx, np.array(p), depth, area, q),
        np.array(s),
        np.array(f),
        direct,
    )


def solve(seed, a, threshold, limit=0):
    z = a["base"] + interp(a["delta"], N)
    for _ in range(3):
        data, s, f, _ = flow(z, threshold, limit)
        sea, lake, idx, p, depth, area, q = data
        power = 0.85 * np.sqrt(area / 1e6) * (0.65 + 0.45 * a["strain"]) * a["resist"]
        power[lake] = 0
        coef = power.ravel().tolist()
        h = z.ravel().tolist()
        p, s, f = [v.tolist() for v in (p, s, f)]
        for i in idx[::-1].tolist():
            j, k, w = p[i], s[i], f[i]
            u = coef[i] * (1 - w) * (1 if abs(j - i) in (1, N) else 0.70710678)
            v = coef[i] * w * (1 if abs(k - i) in (1, N) else 0.70710678)
            h[i] -= (
                u * max(0, h[i] - max(0, h[j])) + v * max(0, h[i] - max(0, h[k]))
            ) / (1 + u + v)
        z = np.array(h).reshape(z.shape)
        z += 0.19 * (smooth(z) - z)
    data, s, f, direct = flow(z, threshold, limit)
    sea, lake, idx, p, depth, area, q = data
    net = network(seed, (z, *data))
    for b in net[0]:
        b.recharge = direct.flat[b.cells].sum()
    assert np.isclose(
        sum(b.recharge for b in net[0]) + direct[sea].sum(), net[2].sum(), rtol=1e-10
    )
    states, _, W, S = lakes(net, "combined")
    bed = z.copy()
    water = np.zeros_like(z)
    for k, b in enumerate(net[0]):
        floor, h, _, _ = states[k]
        g = b.cells
        bed.flat[g] = np.maximum(bed.flat[g], floor)
        water.flat[g] = np.maximum(0, h - bed.flat[g])
    assert np.isclose((bed - z).sum() * 125**2, S[3], rtol=1e-8)
    assert np.isclose(water.sum() * 125**2, W[5], rtol=1e-8)
    river = (area >= 5e6) & ~(sea | lake) & (q > 0)

    def step(v):
        return (v - np.arange(v.size)).reshape(z.shape)[CORE]

    return dict(
        z=bed[CORE],
        sea=sea[CORE],
        lake=water[CORE] > 1.5,
        wet=((water > 0.01) & (water <= 1.5))[CORE],
        depth=water[CORE],
        river=river[CORE],
        q=q[CORE],
        step=step(p),
        other=step(s),
        fraction=f.reshape(z.shape)[CORE],
        initial_lake=lake[CORE],
        area=area[CORE],
    )


def metrics(a):
    mask = a["river"]
    step = a["step"]
    gaps = 0
    length = 0
    covered = 0
    counts = []
    for i, j in zip(*np.where(mask)):
        d = step[i, j]
        y = round(d / N)
        x = d - N * y
        u, v = i + y, j + x
        if (
            0 <= u < 512
            and 0 <= v < 512
            and not (mask[u, v] or a["sea"][u, v] or a["initial_lake"][u, v])
        ):
            gaps += 1
        if (
            0 <= i - y < 512
            and 0 <= j - x < 512
            and mask[i - y, j - x]
            and step[i - y, j - x] == d
        ):
            continue
        n = 0
        while 0 <= i < 512 and 0 <= j < 512 and mask[i, j] and step[i, j] == d:
            n += 1
            i += y
            j += x
        reach = n * np.hypot(y, x) * 0.125
        counts.append(reach)
        length += reach
        if reach >= 1:
            covered += reach
    return (length, 100 * covered / length, max(counts), gaps, a["lake"].sum() / 64)


def plane_test():
    y, x = np.indices((33, 33))
    dry = (x > 0) & (x < 32) & (y > 0) & (y < 32)
    center = 16 * 33 + 16
    angles = []
    for deg in range(360):
        theta = np.radians(deg)
        z = 100 - x * np.cos(theta) - y * np.sin(theta)
        r = np.arange(z.size)
        slope = 0
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if not (di or dj):
                    continue
                g = (z[16, 16] - z[16 + di, 16 + dj]) / np.hypot(di, dj)
                if g > slope:
                    r[center] = center + di * 33 + dj
                    slope = g
        p, s, f = facets(z, r, dry)

        def error(a, b, w):
            i, j = np.unravel_index([a, b], z.shape)
            angle = np.arctan2(np.dot(i - 16, [1 - w, w]), np.dot(j - 16, [1 - w, w]))
            return abs((np.degrees(angle) - deg + 180) % 360 - 180)

        angles.append(
            [error(r[center], r[center], 0), error(p[center], s[center], f[center])]
        )
    print(
        "planes mean angular errors D8 facets %.4f %.4f"
        % tuple(np.mean(angles, axis=0))
    )
    assert np.max(np.array(angles)[:, 1]) < 1e-6


def paths(a):
    stride = int(a.get("stride", N))
    nxt = {}
    prev = {}
    outlets = []
    for i, j in zip(*np.where(a["river"])):
        step = a["step"][i, j]
        y = round(step / stride)
        t = (i + y, j + step - stride * y)
        nxt[i, j] = t
        if min(t) >= 0 and max(t) < len(a["z"]):
            if a["sea"][t]:
                outlets.append((i, j))
            if a["river"][t]:
                prev.setdefault(t, []).append((i, j))
    lines = []
    for node in outlets:
        line = [node]
        while node in prev:
            node = max(prev[node], key=lambda v: a["q"][v])
            line.append(node)
        line.reverse()
        if min(line[0]) > 0 and max(line[0]) < len(a["z"]) - 1:
            lines.append(line)
    return nxt, prev, sorted(lines, key=lambda path: -a["q"][path[-1]])


YEAR = 31557600


def points(a, nxt):
    pos = {}
    z = a["z"]
    for (i, j), (u, v) in nxt.items():
        dy, dx = v - j, i - u
        t = 0
        if 0 < i < len(a["z"]) - 1 and 0 < j < len(a["z"]) - 1:
            left, r = z[i - dy, j - dx], z[i + dy, j + dx]
            c = z[i, j]
            # Fit a transverse parabola only between two higher banks.
            if min(left, r) > c:
                t = np.clip(0.5 * (left - r) / (left + r - 2 * c), -0.4, 0.4)
        pos[i, j] = np.array([j + dx * t, i + dy * t])
    return pos


def width(a, v):
    # Symbol weight for maps only.
    return 6 * np.sqrt(a["q"][v] / YEAR)


def render(a, window=(0, 0, 512), size=1024, highlight=None):
    nxt, prev, lines = paths(a)
    pos = points(a, nxt)
    x, y, n = window
    base = map_image(dict(a, river=np.zeros_like(a["river"])))
    im = base.crop((x * 2, (512 - y - n) * 2, (x + n) * 2, (512 - y) * 2)).resize(
        (size * 2, size * 2), Image.Resampling.BICUBIC
    )
    d = ImageDraw.Draw(im)

    def xy(v):
        j, i = pos.get(v, (v[1], v[0]))
        return ((j + 0.5 - x) * size * 2 / n, (y + n - i - 0.5) * size * 2 / n)

    for v in list(nxt) + list(highlight or []):
        u = nxt[v]
        w = max(2, round((0.8 + width(a, v) * 0.62) * size / 650))
        d.line(
            [xy(v), xy(u)],
            fill="#075180" if not highlight or v not in highlight else "#ffe278",
            width=w,
        )
    if highlight:
        for v in (highlight[0], highlight[-1]):
            u, t = xy(v)
            d.ellipse(
                (u - 13, t - 13, u + 13, t + 13),
                fill="#fff5cd",
                outline="#11293e",
                width=4,
            )
    return im.resize((size, size), Image.Resampling.LANCZOS)


def chart(a):
    nxt, prev, lines = paths(a)
    line = max(lines, key=lambda path: sum(len(prev.get(v, [])) > 1 for v in path))
    assert a["sea"][nxt[line[-1]]]
    q = np.array([a["q"][v] / YEAR for v in line])
    assert np.all(np.diff(q) >= -1e-10)
    pos = points(a, nxt)
    km = np.r_[
        0,
        np.cumsum(
            np.linalg.norm(np.diff([pos[v] for v in line], axis=0), axis=1) * 0.125
        ),
    ]
    joins = [k for k, v in enumerate(line) if len(prev.get(v, [])) > 1]
    print("region 137 km area_km2 potential_m3s")
    for k in [0, *joins, len(line) - 1]:
        v = line[k]
        print("%.3f %.3f %.5f" % (km[k], a["area"][v] / 1e6, q[k]))
    im, d, label = sheet(1240, 708)
    label(26, 16, "Du premier tronçon visible à la mer", 31, bold=True)
    label(
        26,
        68,
        "Région 137    /    En jaune, un cours d’eau et ses cinq confluences principales    /    Nord en haut",
        19,
    )
    im.paste(render(a, (161, 335, 118), 530, line), (26, 118))
    label(595, 119, "Débit potentiel moyen en m³/s", 21, bold=True)

    def xy(k):
        return (620 + 550 * km[k] / km[-1], 505 - 400 * q[k])

    for m in (0, 0.2, 0.4, 0.6, 0.8):
        y = 505 - 400 * m
        d.line((620, y, 1171, y), fill="#425968")
        label(578, y - 12, ("%.1f" % m).replace(".", ","), 16)
    d.line([xy(k) for k in range(len(q))], fill="#ffdb83", width=4)
    for k in joins:
        x, y = xy(k)
        d.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#fff8e6")
    label(616, 516, "0 km", 16)
    label(1050, 516, ("%.1f km" % km[-1]).replace(".", ","), 16)
    label(
        595,
        565,
        "Surface drainée    %.1f → %.1f km²"
        % (a["area"][line[0]] / 1e6, a["area"][line[-1]] / 1e6),
        20,
    )
    label(595, 604, "Débit estimé    %.2f → %.2f m³/s" % (q[0], q[-1]), 20, "#ffdb83")
    label(
        26,
        665,
        "Les points indiquent les confluences. Débit calculé avant les pertes lacustres. Largeur des traits exagérée.",
        17,
    )
    im.save(OUT / "drainage-fleuve.png")


def finish(results):
    plane_test()
    print("seed method total_km pct_straight_ge_1km longest_km gaps lake_km2")
    for seed, rows in sorted(results.items()):
        for name, a in zip(
            ("D8", "bend", "facets", "hybrid", "hybrid4", "hybrid6", "combined"), rows
        ):
            print(seed, name, "%.3f %.3f %.3f %d %.3f" % metrics(a))
        a = rows[-1]
        assert metrics(a)[3] == 0
        nxt, _, _ = paths(a)
        pos = points(a, nxt)
        offsets = np.zeros((512, 512, 2))
        for (i, j), xy in pos.items():
            offsets[i, j] = (xy - [j, i]) * 125
        print("shifted river cells", np.count_nonzero(np.any(offsets != 0, axis=2)))
        np.savez_compressed(OUT / f"drainage-{seed}.npz", **a, offset_xy_m=offsets)
        render(a).save(OUT / f"drainage-{seed}.png")
    chart(results[137][-1])


def experiment(seed):
    from fusion_probe import refine

    a = couple(seed, 2)
    return [refine(seed, a), refine(seed, a, True)] + [
        solve(seed, a, t, mode)
        for t, mode in [(np.inf, 0), (64, 0), (64, 4), (64, 6), (64, -1)]
    ]


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    seeds = (7, 42, 137)
    with ProcessPoolExecutor(max_workers=3) as pool:
        finish(dict(zip(seeds, pool.map(experiment, seeds))))
