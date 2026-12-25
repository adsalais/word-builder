"""Finite-support hillslope relief, sampled before bank carving. Units in metres."""

import numpy as np
from refine import draw, interpolate

STEPS = 12
HALO = STEPS + 5  # slope, three debris transfers and the cubic stencil


def field(seed, x, y):
    """Smooth lattice field with independent keys even on rotated grids."""
    i, j = np.floor(x), np.floor(y)
    u, v = x - i, y - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    i, j = i.astype(np.int64).astype(np.uint64), j.astype(np.int64).astype(np.uint64)

    def corner(dx, dy):
        a = (
            (i + dx) * np.uint64(0x9E3779B97F4A7C15)
            ^ (j + dy) * np.uint64(0x94D049BB133111EB)
            ^ np.uint64(seed)
        )
        a = (a ^ (a >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        a = (a ^ (a >> 27)) * np.uint64(0x94D049BB133111EB)
        return ((a ^ (a >> 31)) >> 11) * (1 / 2**52) - 1

    return (1 - v) * ((1 - u) * corner(0, 0) + u * corner(1, 0)) + v * (
        (1 - u) * corner(0, 1) + u * corner(1, 1)
    )


def redistribute(z, r, rain, weak, mobile, state=None):
    """Route rain and entrained rock down a fixed surface. Closed outer edges."""
    dirs = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    flux = []
    total = np.zeros_like(z)
    slope = np.zeros_like(z)
    for i, j in dirs:
        s = np.maximum(0, (z - np.roll(z, (-i, -j), (0, 1))) / (r * np.hypot(i, j)))
        if i:
            s[-1 if i > 0 else 0, :] = 0
        if j:
            s[:, -1 if j > 0 else 0] = 0
        s *= np.roll(mobile, (-i, -j), (0, 1))
        slope = np.maximum(slope, s)
        flux.append(s**4)
        total += flux[-1]
    weights = [f / np.where(total > 0, total, 1) for f in flux]

    def route(load):
        return sum(np.roll(load * w, d, (0, 1)) for w, d in zip(weights, dirs))

    water = rain
    for _ in range(STEPS):
        water = rain + route(water)
    cut = (
        r
        * weak
        * (
            0.30 * np.tanh(slope * np.sqrt(water) * 0.82)
            + 0.4 * np.maximum(slope - 0.58, 0)
        )
    )
    cut = np.minimum(cut, 0.65 * r) * mobile
    if state is not None:
        return state.event(cut, route, slope, mobile)
    # Incoming debris travels farther on steep ground. Sinks keep all arrivals.
    carry = cut
    change = -cut
    for _ in range(3):
        received = route(carry)
        change += received
        carry = received * np.minimum(0.85, slope * 1.6) * mobile
        change -= carry
    return change + carry


class Hillslope:
    """One local storm sequence. All inventories are thicknesses in metres."""

    def __init__(self, profile, cover, fraction):
        self.profile = profile
        self.fine = cover * fraction
        self.coarse = cover - self.fine
        self.removed = np.zeros_like(cover)
        self.generated = np.zeros_like(cover)

    def event(self, work, route, slope, mobile):
        # Exhaust the loose cover before cutting the underlying rock.
        cover = self.fine + self.coarse
        loose = np.minimum(cover, work)
        ratio = np.divide(loose, cover, out=np.zeros_like(work), where=cover > 0)
        rock, fines = self.profile.cut(work - loose, self.removed)
        self.removed += rock
        self.generated += fines
        change = np.zeros_like(work)
        for pool, fresh, travel in (
            (self.fine, fines, 1.6),
            (self.coarse, rock - fines, 0.65),
        ):
            lifted = pool * ratio
            pool -= lifted
            carry = lifted + fresh
            change -= carry
            for i in range(3):
                received = route(carry)
                carry = (
                    received * np.minimum(0.85, slope * travel) * mobile
                    if i < 2
                    else 0.0
                )
                pool += received - carry
                change += received - carry
        return change


def grid(world, x, y, r, diagnostics=None, cycles=1):
    bx, by = x / world.h - 0.5, y / world.h - 0.5

    def at(k):
        return interpolate(world.data[k], bx, by)

    active = np.clip(1 - 2 * interpolate(world.protected, bx, by), 0, 1)
    angle = draw(world.seed, "dip", 0, 0) * np.pi
    c, s = np.cos(angle), np.sin(angle)
    u, v = x * c + y * s, y * c - x * s
    key = world.seed + 1000 * r
    warp = field(key, u / (9 * r), v / (12 * r))
    ridge = field(key + 1, u / (5 * r) + 0.42 * warp, v / (14 * r) + 0.25 * warp)
    patch = field(key + 2, (u + v) / (7 * r), (v - u) / (5 * r))
    z = at("z")
    cover = np.exp(-at("sediment") / 6)
    supply = 1 - np.exp(-at("colluvium") / 65)
    lava = np.clip(
        at("cap_depth" if "bed_offsets" in world.data else "lava") / 240, 0, 1
    )
    # Follow the same dip and folds as the fine outcrops. The weathering
    # front undulates along strike and breaks up under thick mantle.
    phase = (z - 0.72 * at("folds") - 0.13 * u - 0.035 * v) / (4 * r) + 0.21 * warp
    bed = np.tanh(3.2 * np.sin(2 * np.pi * phase))
    strength = np.clip(1.3 - 0.48 * at("erodibility") + 0.24 * bed, 0.12, 1)
    exposure = cover * (1 - 0.64 * supply)
    rib = 0.4 - np.abs(ridge)
    shape = (0.45 + 0.7 * exposure) * (0.88 * ridge + 0.32 * patch) + exposure * (
        0.47 * bed + 0.5 * rib
    )
    # Broken flow fronts follow the lava surface rather than sedimentary strike.
    crust = field(
        key + 3, (v + u) / (9 * r) + 0.4 * patch, (v - u) / (9 * r) + 0.45 * warp
    )
    flow = 0.68 * patch + 0.48 * warp + 1.36 * (0.39 - abs(crust))
    shape = (1 - lava) * shape + lava * flow
    if r == 2:
        shape *= 0.45 + 0.33 * strength
    # Finer scarps sit on the same broad landforms, without shifting their crest.
    relief = active * r * shape
    state = None
    initial = z + relief
    if "bed_offsets" in world.data:
        from bed_erosion import build

        sediment = at("sediment")
        profile = build(world, x, y, initial - sediment, 0.65 * r * cycles)
        state = Hillslope(profile, sediment, at("cover_fines"))
    rain = at("rain")
    delta = np.zeros_like(initial)
    # Runtime tiles use exactly one event. Multi-cycle probes are closed
    # regions and rebuild the flow graph on the evolving surface each time.
    for _ in range(cycles):
        delta += redistribute(
            initial + delta, r, rain, 1 - 0.78 * strength, active, state
        )
    if diagnostics is not None and state is not None:
        diagnostics.update(
            initial=initial,
            cover=sediment,
            change=delta,
            cut=state.removed,
            fines=state.generated,
            remaining=state.fine + state.coarse,
            deposited_fines=state.fine,
        )
    return relief + delta


def reconstruct(a, u, v):
    # Separable cubic B-spline. Smooth the grid slopes without ringing at contacts.
    def axis(a, t):
        i = np.floor(t).astype(int)
        f = t - i
        return (
            a[:, i - 1] * (1 - f) ** 3
            + a[:, i] * (4 - 6 * f * f + 3 * f**3)
            + a[:, i + 1] * (1 + 3 * f + 3 * f * f - 3 * f**3)
            + a[:, i + 2] * f**3
        ) / 6

    return axis(axis(a, u.ravel()).T, v.ravel()).T


def sample(world, x, y, spacing):
    result = np.zeros((y.size, x.size))
    for r in (16, 2):
        t = np.clip(2 - spacing / (r * 1000), 0, 1)
        if not t:
            continue
        # PERF (Rust): cache intersecting aligned windows between LOD rings.
        # Bound temporary stencil buffers even on sparse wide requests.
        chunk = max(1, int(512 * r * 1000 / spacing))
        for j in range(0, y.size, chunk):
            for i in range(0, x.size, chunk):
                u = x[:, i : i + chunk] / r
                v = y[j : j + chunk, :] / r
                left = int(np.floor(u.min())) - HALO
                low = int(np.floor(v.min())) - HALO
                gx = np.arange(left, int(np.floor(u.max())) + HALO + 2)[None, :] * r
                gy = np.arange(low, int(np.floor(v.max())) + HALO + 2)[:, None] * r
                a = grid(world, gx, gy, r)
                result[j : j + chunk, i : i + chunk] += (
                    t * t * (3 - 2 * t) * reconstruct(a, u - left, v - low)
                )
    return result
