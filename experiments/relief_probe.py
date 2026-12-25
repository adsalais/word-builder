"""Experimental padded terrain with variable ridge belts and drainage incision."""

import numpy as np
from offline_probe import (
    structure,
    interp,
    smooth,
    route,
    rainfall,
    relief as base,
    climate,
    trial,
)
from render_map import draw_map


N = 768
P = 128
CORE = np.s_[P:-P, P:-P]
H = 125


def field(seed, key, x, y, spacing):
    # Rotate each gradient lattice independently.
    rng = np.random.default_rng([seed, 998, key])
    theta = rng.random() * np.pi
    c, s = np.cos(theta), np.sin(theta)
    u = (x * c + y * s) / spacing
    v = (y * c - x * s) / spacing
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - j
    tx, ty = a**3 * (10 + a * (6 * a - 15)), b**3 * (10 + b * (6 * b - 15))
    phi = rng.uniform(0, 2 * np.pi, (512, 512))
    gx, gy = np.cos(phi), np.sin(phi)
    z = 0.0
    for di, wx in enumerate((1 - tx, tx)):
        for dj, wy in enumerate((1 - ty, ty)):
            ij = (i + di, j + dj)
            z += wx * wy * (gx[ij] * (a - di) + gy[ij] * (b - dj))
    return z * 2.15


def relief(seed, mountain=False, capture=None, warp_scale=1.0):
    t = (np.arange(N) + 0.5 - P) * H
    x, y = np.meshgrid(t, t)
    warp = []
    for k in (0, 10):
        warp.append(
            sum(
                amp * field(seed, k + i, x, y, L)
                for i, (amp, L) in enumerate(
                    [(4600, 21000), (1800, 8500), (660, 3700), (240, 1600)]
                )
            )
        )
    if warp_scale == 2:
        # Broad bends in the boundary, with short deflections limited to prevent excessive folds.
        warp = [
            a
            + 4700 * field(seed, 90 + k, x, y, 18500)
            + 620 * field(seed, 92 + k, x, y, 4300)
            for k, a in enumerate(warp)
        ]
    else:
        warp = [a * warp_scale for a in warp]
    u, v = x + warp[0], y + warp[1]
    xy = np.stack([a.reshape(192, 4, 192, 4).mean((1, 3)) for a in (u, v)], 2)
    history, guide = [], {}
    crust, continent, up, f = structure(
        seed,
        coordinates=xy,
        history=history,
        tectonics=guide if capture is not None else None,
    )
    if capture is not None:
        capture.update(history=history, guide=guide, continent=continent)
    # Spread the crust transition over several kilometers.
    for _ in range(22):
        crust = smooth(crust)
    if mountain:
        # Regional root of the uplifted range, smoothed on the forcing grid.
        root = np.maximum(0, up)
        for _ in range(40):
            root = smooth(root)
        root = interp(root, N)
    up = interp(up, N)
    broad = interp(crust, N)
    strain = interp(f, N)

    def g(key, L):
        return field(seed, key, x, y, L)

    mass = g(30, 25500) * 385 + g(31, 13000) * 230 + g(32, 6600) * 102
    extent = np.clip(
        0.15 + strain * 0.45 + np.maximum(0, up) / 540 + 0.36 * g(33, 13300), 0, 1
    )
    ridges = np.zeros_like(x)
    for i, (L, amp) in enumerate(
        [(9000, 230), (4500, 128), (2200, 65), (1100, 31), (550, 13), (320, 5)]
    ):
        a = field(seed, 40 + i, x + 0.23 * warp[0], y + 0.23 * warp[1], L)
        ridges += amp * (0.48 - abs(a))
    base = 0.38 * broad + mass
    datum = np.quantile(base[CORE], 0.45)
    z = (
        base
        - datum
        + up * (0.63 + 0.32 * g(50, 8800))
        + extent * (220 + ridges * 1.35)
        + g(51, 3100) * 52
        + g(52, 1350) * 22
        + g(53, 620) * 9
    )
    z -= np.quantile(z[CORE], 0.45)
    edge = np.minimum.reduce([x + 16000, y + 16000, 80000 - x, 80000 - y])
    taper = np.clip((edge - 1000) / 10000, 0, 1)
    # Spatially varying erodibility and local weathered rock relief.
    resistance = (
        0.48 * g(60, 3500) + 0.34 * g(61, 1550) + 0.24 * g(62, 740) + 0.14 * g(63, 355)
    )
    z += resistance * (20 + 45 * extent)
    if capture is not None:
        capture.update(taper=taper, scale=0.63 + 0.32 * g(50, 8800))
    if mountain:
        belt = np.clip(root / 160, 0, 1.4)
        modulation = (
            np.clip(0.90 + 0.42 * g(55, 12500), 0.38, 1.26) if warp_scale == 2 else 1
        )
        z += (
            float(mountain)
            * belt
            * modulation
            * (1100 + 1.5 * ridges + 100 * g(54, 6500))
        )
    return (
        z * taper - 850 * (1 - taper),
        strain,
        np.clip(1 - 0.8 * resistance, 0.4, 1.8),
    )


def accumulate(z, adjust=None):
    sea, lake, idx, r, depth = route(z)
    if adjust is not None:
        adjust(z, sea, lake, idx, r, depth)

    def avg(a):
        return a.reshape(192, 4, 192, 4).mean((1, 3))

    rain = rainfall(avg(np.where(sea, 0, z)), avg(sea) >= 0.5).repeat(4, 0).repeat(4, 1)
    land = ~(sea | lake)
    q = np.where(land, 0.7 * np.maximum(0, rain - 0.02 * (23 - 0.0065 * z)), 0) * H**2
    count = land.ravel().astype(int).tolist()
    vol = q.ravel().tolist()
    receiver = r.tolist()
    for i in idx.tolist():
        j = receiver[i]
        count[j] += count[i]
        vol[j] += vol[i]
    assert np.isclose(np.array(vol)[sea.ravel()].sum(), q.sum())
    area = np.array(count).reshape(z.shape) * H**2
    return sea, lake, idx, r, depth, area, np.array(vol).reshape(z.shape)


def straight(mask, q, r, n):
    # Longest exact same-direction sequence on a connected active flow path.
    active = (mask & (q > 0)).ravel()
    longest = 0
    for i in np.flatnonzero(active):
        step = r[i] - i
        length = 0
        while active[i] and r[i] - i == step:
            length += 1
            i = r[i]
        longest = max(longest, length * H * (1 if abs(step) in (1, n) else np.sqrt(2)))
    return longest


def reference(seed):
    a, b, k, _ = base(seed, 512, structure(seed))
    z = a + b
    ocean, lake, idx, r, depth = route(z)
    _, flow = climate(z, ocean, lake)
    mask, q, *_ = trial(z, k, ocean, lake, idx, r, flow)
    return straight(mask, q, r, 512)


def run(seed, mountain=False):
    z, strain, erodibility = relief(seed, mountain)
    for k in range(5):
        sea, lake, idx, r, depth, area, q = accumulate(z)
        print(
            seed,
            k,
            "dry and lake %",
            round((~(sea | lake))[CORE].mean() * 100, 2),
            round(lake[CORE].mean() * 100, 2),
            "max m",
            round(z[CORE].max()),
        )
        if k == 4:
            break
        # Implicit downstream-first stream-power experiment, fixed basin outlets.
        a = 1.25 * np.sqrt(area / 1e6) * (0.65 + 0.45 * strain) * erodibility
        a[lake] = 0
        coef = a.ravel().tolist()
        h = z.ravel().tolist()
        receiver = r.tolist()
        for i in idx[::-1].tolist():
            j = receiver[i]
            w = coef[i] * (1 if abs(j - i) in (1, N) else 0.70710678)
            h[i] -= max(0, h[i] - max(0, h[j])) * w / (1 + w)
        z = np.array(h).reshape(z.shape)
        z += 0.19 * (smooth(z) - z)
    mask = (area >= 5e6) & ~(sea | lake)
    shown = np.zeros_like(mask)
    shown[CORE] = mask[CORE]
    print(
        "longest straight active river run in meters, baseline and trial %.0f %.0f"
        % (reference(seed), straight(shown, q, r, N))
    )
    draw_map(
        seed,
        z[CORE],
        sea[CORE],
        lake[CORE],
        depth[CORE],
        mask[CORE],
        q,
        r,
        N,
        P,
        "mountain" if mountain else "relief",
    )

    return z, sea, lake, idx, r, depth, area, q


if __name__ == "__main__":
    import sys

    for seed in map(int, sys.argv[1:] or [7, 42, 137]):
        run(seed)
