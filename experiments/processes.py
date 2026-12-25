"""Coarse continental processes. Coordinates, water equivalents and heights in metres."""

import numpy as np
from lake_probe import basins


def eruption(x, y, cx, cy, height, seed, vent, epoch):
    # All pulses at a site share a fissure system. Local vents migrate between eruptions.
    rng = np.random.default_rng([seed, 161, vent])
    angle = rng.uniform(0, 2 * np.pi)
    length = rng.uniform(13000, 23000)
    width = length * rng.uniform(0.49, 0.85)
    collapse = rng.random() < 0.42
    event = np.random.default_rng([seed, 162, vent, epoch])
    c, s = np.cos(angle), np.sin(angle)
    u = ((x - cx) * c + (y - cy) * s) / length
    v = (-(x - cx) * s + (y - cy) * c) / width
    offset = event.uniform(-0.6, 0.6)
    r = np.hypot(u - offset * 0.46, v + 0.17 * np.sin(4 * u + angle))
    az = np.arctan2(v, u)
    r *= 1 + 0.14 * np.sin(3 * az + angle) + 0.09 * np.cos(5 * az + epoch)
    main = np.maximum(0, 1 - r**1.45) ** 2
    if collapse:
        main *= 1 - 0.88 * np.exp(-((u / 0.29) ** 2 + (v / 0.34) ** 2))
    flank = np.exp(
        -(((u - 1.6 * offset) / 0.32) ** 2) - ((v - 0.30 * np.cos(epoch)) / 0.44) ** 2
    )
    raw = main + 0.52 * flank * (abs(u) < 2) * (abs(v) < 2)
    # Match the volume of the original pulse on this grid.
    target = np.maximum(0, 1 - np.hypot(x - cx, y - cy) / 15000).sum() * height
    return raw * (target / max(raw.sum(), 1e-12))


def balance_lakes(z, lake, stored):
    """Invert the discrete volume-height curve within each depression."""
    for cells in basins(lake):
        if len(cells) < 2:
            continue
        bed = z.flat[cells]
        volume = stored.flat[cells].sum()
        if volume <= 0:
            continue
        ordered = np.sort(bed)
        stage = np.min((volume + np.cumsum(ordered)) / np.arange(1, len(cells) + 1))
        stored.flat[cells] = np.maximum(stage - bed, 0)


def capacity(perm):
    return 50 + 175 * perm


def aquifer(z, sea, water, perm, stock, dt):
    # One unconfined layer. Conductivity and capacity depend on permeability.
    old = stock.sum()
    recharge = np.minimum(water * dt * (0.08 + 0.45 * perm), 120 + 240 * perm) * (~sea)
    stock += recharge
    room = capacity(perm)
    for _ in range(4):
        head = np.where(sea, 0, z + (stock - room) / 0.22)
        flux = []
        for axis in (0, 1):
            left = (
                (slice(None, -1), slice(None))
                if axis == 0
                else (slice(None), slice(None, -1))
            )
            right = (
                (slice(1, None), slice(None))
                if axis == 0
                else (slice(None), slice(1, None))
            )
            mobility = 0.012 + 0.04 * np.minimum(perm[left], perm[right])
            transfer = (head[left] - head[right]) * mobility
            transfer = np.clip(
                transfer,
                -0.24 * stock[right] * (~sea[right]),
                0.24 * stock[left] * (~sea[left]),
            )
            flux.append((left, right, transfer))
        for left, right, transfer in flux:
            stock[left] -= transfer
            stock[right] += transfer
    release = np.where(
        sea,
        stock,
        np.maximum(stock - room, 0) + np.minimum(stock, room) * (0.13 + 0.44 * perm),
    )
    stock -= release
    assert stock.min() >= -1e-8 and np.isclose(
        old + recharge.sum(), stock.sum() + release.sum()
    )
    return water - recharge / dt + release / dt, release / dt


def waves(z, sea, h):
    """Integrate wind-weighted, depth-limited fetch from eight directions."""
    energy = np.zeros_like(z)
    wet = sea.astype(float)
    efficiency = np.sqrt(np.clip(-z / 25, 0, 1))
    # Direction pairs use the same annual prevailing winds as the atmosphere.
    for turn, weight in enumerate((0.38, 0.155, 0.26, 0.205)):
        ocean, deep, out = [np.rot90(a, turn) for a in (wet, efficiency, energy)]
        for diagonal in (0, 1):
            dx = h * np.hypot(1, diagonal)
            fetch = np.zeros(len(ocean))
            for j in range(ocean.shape[1]):
                if diagonal:
                    fetch[1:] = fetch[:-1]
                    fetch[0] = 0
                out[:, j] += (
                    weight
                    * (0.65 if not diagonal else 0.35)
                    * (-np.expm1(-fetch / 42000))
                )
                fetch = (fetch + dx * deep[:, j]) * ocean[:, j]
    return np.clip(energy, 0, 1)
