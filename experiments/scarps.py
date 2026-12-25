"""Finite-range differential erosion and cliff retreat on a 4 m lattice."""

import numpy as np
import joints
from glacial_relief import surface, bedforms
from midrelief import field, reconstruct
from refine import interpolate

CELL = 4
PULSES = 13
SETTLE = 6
# Each pulse reads a neighbour for failure, then a donor and its neighbours.
HALO = 3 * PULSES + 2 * SETTLE + 2
DIRS = tuple((j, i) for j in (-1, 0, 1) for i in (-1, 0, 1) if i or j)


def neighbour(z, j, i):
    a = np.roll(z, (-j, -i), (0, 1))
    if j:
        a[-1 if j > 0 else 0, :] = z[-1 if j > 0 else 0, :]
    if i:
        a[:, -1 if i > 0 else 0] = z[:, -1 if i > 0 else 0]
    return a


def slide(bed, loose, active, limit=0.68):
    z = bed + loose
    total = np.zeros_like(bed)
    excess = []
    peak = np.zeros_like(bed)
    for j, i in DIRS:
        h = np.maximum(
            z - neighbour(z, j, i) - limit * CELL * np.hypot(j, i), 0
        ) * neighbour(active, j, i)
        peak = np.maximum(peak, h)
        excess.append(h * h)
        total += excess[-1]
    mass = np.minimum(loose, 0.42 * peak) * active
    rate = mass / np.where(total > 0, total, 1)
    return (
        loose - mass + sum(np.roll(rate * h, d, (0, 1)) for h, d in zip(excess, DIRS))
    )


def evolve(z, rate, active, rock, stability=1.0, repose=0.68):
    """Metres per cell. Weathered fines leave this local budget. Blocks remain."""
    bed = z.copy()
    talus = np.zeros_like(z)
    fines = np.zeros_like(z)
    failed = np.zeros_like(z)
    for _ in range(PULSES):
        hard, joint = rock(bed)
        wear = active * rate * (1 - 0.965 * hard) * np.exp(-talus / 2)
        exposed = bed + talus
        support = np.minimum.reduce([neighbour(exposed, j, i) for j, i in DIRS])
        free = np.maximum(0, bed - support)
        # Proxy for loss of lateral support. Intact caprock bridges higher faces.
        limit = stability * (13 + 48 * hard) * (1 - 0.65 * joint)
        collapse = np.minimum(0.52 * np.maximum(0, free - limit), 18) * active
        bed -= wear + collapse
        fines += wear
        failed += collapse
        talus = slide(bed, talus + collapse, active, repose)
    for _ in range(SETTLE):
        talus = slide(bed, talus, active, repose)
    return dict(cut=fines, failed=failed, talus=talus, delta=bed + talus - z)


def grid(world, x, y):
    from terrain import geology

    bx, by = x / world.h - 0.5, y / world.h - 0.5

    def at(k):
        return interpolate(world.data[k], bx, by)

    z = surface(world.data["z"], bx, by)
    exposure = np.clip(1 - 2 * interpolate(world.protected, bx, by), 0, 1)
    ice = surface(world.data["ice"], bx, by)
    ribs = exposure * bedforms(world, x, y, at("glacial_cut"), at("sediment"), ice)
    z += ribs
    exposure *= np.exp(-at("sediment") / 14 - ice / 20)

    # A regional slope estimate avoids using the size of the query window.
    def height(dx, dy):
        return interpolate(world.data["z"], bx + dx / world.h, by + dy / world.h)

    grade = (
        np.hypot(height(120, 0) - height(-120, 0), height(0, 120) - height(0, -120))
        / 240
    )
    drive = np.clip((grade - 0.045) / 0.31, 0, 1)
    active = ((exposure > 0.01) & (drive > 0)).astype(float)
    if not (drive * active).any():
        return dict(
            cut=np.zeros_like(z),
            failed=np.zeros_like(z),
            talus=np.zeros_like(z),
            delta=np.zeros_like(z),
            ribs=ribs,
        )
    folds = at("folds")
    seed = world.seed
    wet = at("rain")
    rough = field(seed + 861, x / 57, y / 57)
    z = z + 6 * rough + 1.6 * field(seed + 862, x / 16, y / 16)
    rate = exposure * drive * (4 + 9 * wet / (1 + wet)) * (1 + 0.21 * rough)

    uv = joints.coords(seed, x, y, z)
    inherited = np.maximum(
        joints.damage(seed, uv, 16), 0.75 * joints.damage(seed, uv, 4)
    )
    rate *= 1 + 0.22 * inherited

    import strata

    column = strata.column(world, x, y)
    cover = at("sediment")
    alteration = at("alteration")

    def rock(bed):
        h, j, _, _ = geology(x, y, bed, folds, seed)
        lith, _ = column(bed - cover)
        h, j = strata.response(lith, h, j, alteration)
        return h * (1 - 0.18 * inherited), np.maximum(j, 0.55 * inherited)

    a = evolve(z, rate, active, rock, repose=at("talus_limit"))
    a["ribs"] = ribs
    return a


def lowpass(a, radius):
    # Filter *before* decimation so distant escarpments do not alias into spikes.
    if not radius:
        return a
    w = np.exp(-0.5 * (np.arange(-radius, radius + 1) / (radius * 0.5)) ** 2)
    w /= w.sum()
    for axis in (0, 1):
        a = sum(k * np.roll(a, i - radius, axis) for i, k in enumerate(w))
    return a


def sample(world, x, y, spacing):
    delta = np.zeros((y.size, x.size))
    talus = np.zeros_like(delta)
    t = np.clip((32000 - spacing) / 19200, 0, 1)
    if t:
        # PERF (Rust): reuse overlapping world-aligned 4 m grids across rings.
        # The full stencil is expensive for distant meshes. Cache before filtering.
        radius = max(0, round(spacing / 3000) - 1)
        halo = HALO + radius
        width = max(1, int(384 * CELL * 1000 / spacing))
        for j in range(0, y.size, width):
            for i in range(0, x.size, width):
                u = x[:, i : i + width] / CELL
                v = y[j : j + width, :] / CELL
                left = int(np.floor(u.min())) - halo
                low = int(np.floor(v.min())) - halo
                gx = np.arange(left, int(np.floor(u.max())) + halo + 2)[None, :] * CELL
                gy = np.arange(low, int(np.floor(v.max())) + halo + 2)[:, None] * CELL
                a = grid(world, gx, gy)
                a["delta"] += a["ribs"]
                for k, out in (("delta", delta), ("talus", talus)):
                    out[j : j + width, i : i + width] = (
                        t
                        * t
                        * (3 - 2 * t)
                        * reconstruct(lowpass(a[k], radius), u - left, v - low)
                    )
    return delta, talus
