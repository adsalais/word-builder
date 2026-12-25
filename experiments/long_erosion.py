"""Offline catchment experiment, metres. Each cycle is an accelerated wet period."""

import numpy as np
from glacial_relief import surface
from midrelief import field
from refine import interpolate
from types import SimpleNamespace
import bed_erosion
import strata
from materials import LUT

CYCLE_YEARS = 8.0  # World time per cycle. Median match of erosion rates over 14 sites.


FLOOD_SLOPE = 0.002  # Loss of flood depth with distance from the river.
PLAIN = 0.02  # Slope beyond which floods hardly leave sediment.
VALLEY = 0.09  # Side slope of the valley a trunk river has already opened.
REACH = 1400.0  # Largest distance from the river shaped by that valley.
SHORE = 0.35  # Share of lake cells around a point where the lake ends.
LINK = 120.0  # Half width of the narrows between joined lake cells.
EMERGED = 0.3  # Height above water at which a deposit counts as land.


def around(a):
    """The nine values around each atlas cell, edges repeated."""
    p = np.pad(a, 1, mode="edge")
    n, m = a.shape
    return np.stack([p[i : i + n, j : j + m] for i in range(3) for j in range(3)])


def inputs(world, cx, cy, n, r, bounds=None):
    """bounds is the outer box of all joined windows, by default this one."""
    if n < 4 or r <= 0:
        raise ValueError("invalid grid")
    axis = (np.arange(n) - (n - 1) / 2) * r
    x = cx + axis[None, :]
    y = cy + axis[:, None]
    high, wide = (v * world.h for v in world.data["z"].shape)
    if min(x.min(), y.min()) < 0 or x.max() > wide or y.max() > high:
        raise ValueError("outside atlas")
    bx, by = x / world.h - 0.5, y / world.h - 0.5

    def at(k):
        return interpolate(world.data[k], bx, by)

    # Same world-space forcing and initial relief in every branch.
    z = surface(world.data["z"], bx, by)
    # Unresolved relief scales with the relief around. Plains stay flat.
    near = around(world.data["z"])
    rough = np.clip((near.max(0) - near.min(0)) / 120, 0.04, 1)
    rough = interpolate(rough, bx, by)
    u, v = x * 0.8 + y * 0.6, y * 0.8 - x * 0.6
    detail = np.zeros_like(z)
    for i, w in enumerate((2200, 1100, 550, 275, 137.5, 68.75)):
        if w >= r:
            detail += rough * 0.042 * w * field(world.seed + 1734 + i, u / w, v / w)
    # Detail may not dig dry land below the sea.
    floor = np.maximum(0.9 * z, 1e-9)
    z += np.where((z > 0) & (detail < 0), floor * np.tanh(detail / floor), detail)
    # Shores follow the terrain. Each lake keeps its atlas level one cell beyond
    # its own cells, so the bank is found on the local surface.
    empty = np.zeros_like(world.data["z"])
    lake = np.asarray(world.data["lake"]) > 0
    stage = np.where(lake, world.data["z"] + world.data.get("water", empty), -np.inf)
    stage = around(stage).max(0)
    known = np.isfinite(stage)
    weight = interpolate(known.astype(float), bx, by)
    level = interpolate(np.where(known, stage, 0.0), bx, by)
    level = np.divide(level, weight, out=np.zeros_like(z), where=weight > 0)

    def touches(k):
        # Interpolation is exactly zero along the axis of a dry atlas cell. Look
        # one step aside, or that line stays dry between two flooded sides.
        side = r / world.h
        return np.maximum.reduce(
            [
                interpolate(world.data[k], bx + i * side, by + j * side)
                for i, j in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
            ]
        )

    # The atlas drops water shallower than 1.5 m, so a lake on flat ground would
    # stop on the edge of a cell. End it on an uneven line and raise a low bank.
    lakeness = at("lake") + sum(
        a * field(world.seed + 1750 + k, u / w, v / w)
        for k, (a, w) in enumerate(((0.3, 1500), (0.16, 600), (0.08, 240)))
    )
    lakeness = np.where(at("lake") > 0, lakeness, np.minimum(lakeness, 0))
    # Water that is joined in the atlas stays joined, down to the outlet river.
    link = np.where(weight > 0, narrows(world, x, y), np.inf)
    link = link * (1 + 0.5 * field(world.seed + 1753, u / 500, v / 500))
    lakeness = np.maximum(lakeness, 1 - (1 - SHORE) * link / max(LINK, 1.2 * r))
    bank = level + 0.2 + 5 * np.clip(SHORE - lakeness, 0, 0.4)
    raised = weight * weight * (3 - 2 * weight) * np.maximum(0, bank - z)
    z = np.where(lakeness < SHORE, z + raised, z)
    z = np.where(link < max(LINK, 1.2 * r), np.minimum(z, level - 1), z)
    # Rivers have opened their valleys long before this window starts.
    trunk = {}
    if hasattr(world, "reaches"):
        valley, grade = valleys(world, x, y, r)
        z = np.minimum(z, valley)
        trunk["grade"] = grade
    # Desert springs: a small pond in a shallow bowl, too small for the atlas.
    pond = np.zeros(z.shape, bool)
    for px, py, size in world.data.get("oases", ()):
        distance = np.hypot(x - px, y - py) / size
        # An uneven shore, the same in every window.
        distance = distance * (
            1 + 0.35 * field(world.seed + 1741, x / (0.8 * size), y / (0.8 * size))
        )
        if distance.min() > 6:
            continue
        rest = float(
            surface(world.data["z"], np.array([px / world.h - 0.5]), np.array([py / world.h - 0.5]))[0, 0]
        ) - 4
        bowl = rest + 3 * (np.minimum(distance, 1) ** 2 - 1) + 5 * np.maximum(0, distance - 1)
        blend = np.clip((distance - 1.5) / 3.5, 0, 1)
        z = np.where(distance < 5, bowl * (1 - blend) + z * blend, z)
        pond |= distance < 1
        level = np.where(distance < 1, rest, level)
    marine = (touches("sea") > 0) & (z <= 0)
    inland = ~marine & (pond | (lakeness >= SHORE) & (z <= level))
    outlet = marine | inland
    # Water level over the flooded cells, and the thickness the atlas settles.
    stand = np.where(inland, level, 0.0)
    settling = interpolate(world.data.get("settling", empty), bx, by)
    if hasattr(world, "reaches"):
        if bounds is None:
            bounds = x[0, 0], y[0, 0], x[0, -1], y[-1, 0]
        trunk.update(rivers(world, x, y, r, rim(outlet), bounds))
    return dict(
        x=x,
        y=y,
        z=z,
        r=r,
        cover=at("sediment"),
        fraction=at("cover_fines"),
        rain=at("rain"),
        outlet=outlet,
        pond=pond,
        stand=stand,
        settling=settling,
        alt=at("alteration"),
        **trunk,
    )


def narrows(world, x, y):
    """Distance in metres to the flow lines that leave each lake cell for more
    lake or for a river. Infinite far from them."""
    out = np.full((len(y), len(x[0])), np.inf)
    a, h = world.data, world.h
    if "step" not in a or "river" not in a:
        return out
    rows, cols = a["z"].shape
    # Bend the lines between their ends, which stay on the cell centres.
    sway = 650 * field(world.seed + 1754, x / 2600, y / 2600)
    sway = sway + 260 * field(world.seed + 1755, x / 900, y / 900)
    lake = np.asarray(a["lake"]) > 0
    i0, i1 = (int(v // h) for v in (y[0, 0] - 2 * h, y[-1, 0] + 2 * h))
    j0, j1 = (int(v // h) for v in (x[0, 0] - 2 * h, x[0, -1] + 2 * h))
    i0, j0 = max(0, i0), max(0, j0)
    for i, j in np.argwhere(lake[i0 : i1 + 1, j0 : j1 + 1]) + (i0, j0):
        step = int(a["step"][i, j])
        di = round(step / (cols + 64))
        dj = step - di * (cols + 64)
        if not (di or dj) or not (0 <= i + di < rows and 0 <= j + dj < cols):
            continue
        if not (lake[i + di, j + dj] or a["river"][i + di, j + dj]):
            continue
        px, py = x - (j + 0.5) * h, y - (i + 0.5) * h
        t = np.clip((px * dj + py * di) / (h * (di * di + dj * dj)), 0, 1)
        length = np.hypot(di, dj)
        across = (px * di - py * dj) / length + 4 * t * (1 - t) * sway
        beyond = (px * dj + py * di) / length - t * h * length
        out = np.minimum(out, np.hypot(across, beyond))
    return out


def valleys(world, x, y, r):
    """Highest ground left by trunk rivers, and the bed level inside them.

    The water surface follows the atlas, which falls all the way to the sea.
    A flat floor a few channel widths across borders the river, then the sides
    rise. grade is infinite outside the river cells.
    """
    shape = len(y), len(x[0])
    top = np.full(shape, np.inf)
    grade = np.full(shape, np.inf)
    lo = np.array([x[0, 0], y[0, 0]])
    hi = np.array([x[0, -1], y[-1, 0]])
    reaches = world.reaches
    margin = world.h + REACH
    near = np.all(
        (np.minimum(reaches.start, reaches.end) <= hi + margin)
        & (np.maximum(reaches.start, reaches.end) >= lo - margin),
        axis=1,
    )
    for k in np.flatnonzero(near):
        path = reaches.original(k)
        length = np.hypot(*np.diff(path[:, :2], axis=0).T).sum()
        s = np.linspace(0, len(path) - 1, int(2 * length / r) + 2)
        for px, py, width, depth, stage in np.column_stack(
            [np.interp(s, np.arange(len(path)), path[:, c]) for c in range(5)]
        ):
            i = slice(*np.searchsorted(y[:, 0], (py - REACH, py + REACH)))
            j = slice(*np.searchsorted(x[0], (px - REACH, px + REACH)))
            if i.start == i.stop or j.start == j.stop:
                continue
            distance = np.hypot(x[:, j] - px, y[i] - py)
            # Sediment covers the floor near the river. It rises gently aside.
            floor = np.maximum(r, 4 * width)
            side = stage + 0.6 + 0.004 * distance
            side += VALLEY * np.maximum(0, distance - floor)
            # Fade out instead of ending on a cliff.
            side[distance > REACH - r] = np.inf
            top[i, j] = np.minimum(top[i, j], side)
            bed = distance <= np.maximum(0.72 * r, width / 2)
            grade[i, j][bed] = np.minimum(grade[i, j][bed], stage - depth)
    return np.minimum(top, grade), grade


def rivers(world, x, y, r, fixed, bounds):
    """Atlas water and sediment along the shared river curves.

    The atlas owns trunk rivers. Every window reads the same path and flow, so a
    river born far outside still arrives with its full discharge and load.

    river is the discharge in metres per cell and year. entry lists each step of
    a river from a fixed cell into an active one, as (row, column, source row,
    source column). entry_load is the sediment it carries there, in metres per
    cell and year. flood is the depth of floods on rivers that come from outside
    the bounds. Sediment of rivers born inside is already simulated here.
    """
    n = len(x[0])
    flood = np.zeros((len(y), n))
    arriving = through(reaches := world.reaches, bounds, r)
    out = np.zeros((len(y), n))
    lo = np.array([x[0, 0], y[0, 0]])
    hi = np.array([x[0, -1], y[-1, 0]])
    margin = world.h
    flux = world.data.get("sediment_flux")
    entry, entry_load = [], []
    near = np.all(
        (np.minimum(reaches.start, reaches.end) <= hi + margin)
        & (np.maximum(reaches.start, reaches.end) >= lo - margin),
        axis=1,
    )
    for k in np.flatnonzero(near):
        path = reaches.original(k)
        length = np.hypot(*np.diff(path[:, :2], axis=0).T).sum()
        s = np.linspace(0, len(path) - 1, int(3 * length / r) + 2)
        px, py, q = [np.interp(s, np.arange(len(path)), path[:, c]) for c in (0, 1, 5)]
        j = np.rint((px - lo[0]) / r).astype(int)
        i = np.rint((py - lo[1]) / r).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < len(y)) & (j < n)
        np.maximum.at(out, (i[ok], j[ok]), q[ok] / r**2)
        if k in arriving:
            depth = 1 + np.interp(s, np.arange(len(path)), path[:, 3])
            np.maximum.at(flood, (i[ok], j[ok]), depth[ok])
        if flux is None:
            continue
        head = flux.flat[reaches.ids[k]]
        tail = head
        if reaches.downstream[k] is not None:
            tail = flux.flat[reaches.ids[reaches.downstream[k]]]
        load = np.linspace(head, tail, len(s)) / r**2
        for t in np.flatnonzero(ok[1:] & ok[:-1]):
            if fixed[i[t], j[t]] and not fixed[i[t + 1], j[t + 1]]:
                entry.append((i[t + 1], j[t + 1], i[t], j[t]))
                entry_load.append(load[t + 1])
    return dict(
        river=out,
        flood=flood,
        entry=np.array(entry, int).reshape(-1, 4),
        entry_load=np.array(entry_load),
    )


def through(reaches, bounds, r):
    """Reaches carrying water that entered the box from outside."""
    lo, hi = np.array(bounds[:2]) + r / 2, np.array(bounds[2:]) - r / 2

    def inside(p):
        return np.all((p >= lo) & (p <= hi), axis=1)

    found = set()
    for k in np.flatnonzero(~inside(reaches.start) & inside(reaches.end)):
        while k is not None and k not in found:
            found.add(int(k))
            k = reaches.downstream[k]
            if k is not None and not inside(reaches.start[k : k + 1])[0]:
                break
    return found


class Column:
    def __init__(self, w, a, cycles, mode):
        if mode not in ("uniform", "flat", "deformed"):
            raise ValueError(mode)
        self.mode = mode
        self.bed = a["z"] - a["cover"]
        self.x, self.y = a["x"], a["y"]
        self.alt = a["alt"]
        if mode == "flat":
            w = SimpleNamespace(data=w.data.copy(), seed=w.seed, h=w.h)
            w.data.pop("bed_motion", None)
        self.limit = 0.035 * a["r"]
        self.profile = bed_erosion.build(
            w, self.x, self.y, self.bed, self.limit * cycles, dynamic=True
        )
        self.initial = strata.column(w, self.x, self.y)(self.bed)[0]
        self.uniform_rate = bed_erosion.efficiency(self.initial, self.alt).mean()
        self.uniform_fines = LUT["fines"][self.initial].mean()

    def cut(self, work, removed):
        if self.mode == "uniform":
            cut = work * self.uniform_rate
            return cut, cut * self.uniform_fines
        return self.profile.cut(work, removed)


def directions(n, r):
    ids = np.arange(n * n).reshape(n, n)
    out = []
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            if i or j:
                out.append(
                    (np.roll(ids, (-j, -i), (0, 1)).ravel(), 1 / (r * np.hypot(j, i)))
                )
    return out


def evolve(a, column, cycles, save=(), *, uplift=None):
    """Erode one isolated window. Its rim is an open outlet."""
    run = march(a, column, cycles, save, uplift)
    try:
        while True:
            next(run)
    except StopIteration as done:
        return done.value


def neighbourhood(world, cx, cy, rows, cols, n, r):
    """Adjacent windows keyed by (row, column), sharing a two-cell overlap.

    The rim of each window lies on the first active cells of its neighbour.
    """
    pitch = (n - 2) * r
    half = np.array([cols * (n - 2) + 1, rows * (n - 2) + 1]) * r / 2
    bounds = cx - half[0], cy - half[1], cx + half[0], cy + half[1]
    return {
        (i, j): inputs(
            world,
            cx + (j - (cols - 1) / 2) * pitch,
            cy + (i - (rows - 1) / 2) * pitch,
            n,
            r,
            bounds,
        )
        for i in range(rows)
        for j in range(cols)
    }


def evolve_tiles(tiles, cycles, save=()):
    """Erode adjacent windows together, exchanging water, sediment and heights.

    Equivalent to one large window, up to rounding.

    tiles maps (row, column) to (inputs, column, uplift). Returns one evolve()
    result per window. "supply" is the solid volume received from neighbours and
    from rivers. "upstream" is what rivers leave at their entrance, out of the
    "carried" total. "spread" is what their floods leave on plains and deltas.
    """
    n = len(next(iter(tiles.values()))[0]["z"])
    rows, cols = [1 + max(k[c] for k in tiles) for c in (0, 1)]
    shape = rows * (n - 2) + 2, cols * (n - 2) + 2

    def cut(k):
        return tuple(slice(v * (n - 2), v * (n - 2) + n) for v in k)

    inner = ~rim(np.zeros((n, n), bool))
    owner = np.zeros(shape, bool)
    for k in tiles:
        owner[cut(k)] |= inner
    runs = {
        k: march(a, c, cycles, save, u, owner[cut(k)] & ~inner)
        for k, (a, c, u) in tiles.items()
    }
    sent = {k: next(run) for k, run in runs.items()}
    result = {}
    while runs:
        # Every cell is owned by at most one window, so the sum is complete.
        total = np.zeros(shape)
        for k, field in sent.items():
            total[cut(k)] += field
        for k in list(runs):
            try:
                sent[k] = runs[k].send(total[cut(k)])
            except StopIteration as done:
                result[k] = done.value
                del runs[k]
    return result


def rim(outlet):
    fixed = outlet.copy()
    fixed[[0, -1], :] = True
    fixed[:, [0, -1]] = True
    return fixed


def march(a, column, cycles, save=(), uplift=None, theirs=None):
    """Generator behind evolve.

    Yields the field moved by each transport hop, then the heights of the cells
    this window owns. Expects the sum over all windows, or None when isolated.
    theirs marks the rim cells owned by a neighbour.
    """
    r = a["r"]
    z = a["z"].copy()
    # Uplift is signed total rock displacement over this run, in metres.
    # Work in material coordinates for cuts, world coordinates for flow.
    motion = 0.0
    if uplift is not None:
        uplift = np.asarray(uplift, dtype=float)
        if uplift.shape != z.shape or not np.isfinite(uplift).all() or cycles < 1:
            raise ValueError("invalid displacement or duration")
        uplift = np.where(a["outlet"], 0.0, uplift)
    wet = a["outlet"].copy()
    mine = ~rim(np.zeros_like(wet))
    if theirs is None:
        theirs = np.zeros_like(wet)
    fixed = rim(wet)
    shared = theirs & ~wet
    shore = np.maximum(a.get("stand", 0.0), a["z"])
    flood = a.get("flood")
    # Trunk rivers keep their graded bed. They carry off whatever falls in.
    grade = a.get("grade", np.full_like(z, np.inf))
    channel_cells = np.isfinite(grade)
    stage = np.zeros_like(z)
    spread = 0.0
    river = a.get("river", 0.0)
    active = ~fixed
    fine = a["cover"] * a["fraction"]
    gravel = a["cover"] - fine
    removed = np.zeros_like(z)
    dirs = directions(len(z), r)
    rain = a["rain"] * (active | shared)
    # Sediment brought by rivers from outside every joined window.
    feed = np.zeros_like(z)
    if len(a.get("entry", ())):
        i, j, si, sj = a["entry"].T
        outside = active[i, j] & ~active[si, sj] & ~shared[si, sj]
        np.maximum.at(feed, (i[outside], j[outside]), a["entry_load"][outside])
    feed *= CYCLE_YEARS
    upstream = 0.0
    snapshots = {}
    export = np.zeros(2)
    generated = np.zeros(2)
    supply = np.zeros(2)
    water = rain
    initial = np.array([fine.sum(), gravel.sum()])
    for step in range(1, cycles + 1):
        # Land rim moves with rock but only receives sediment. Water stays fixed.
        if uplift is not None:
            target = uplift * (step / cycles)
            z += target - motion
            motion = target

        slopes = [
            np.maximum(0, (z.ravel() - z.ravel()[idx]) * inv) * active.ravel()
            for idx, inv in dirs
        ]
        slope = np.maximum.reduce(slopes).reshape(z.shape)
        weights = np.array(slopes) ** 3
        total = weights.sum(0)
        weights /= np.where(total > 0, total, 1)

        # PERF (Rust) Stream eight face fluxes without materialising a graph per cycle.
        def route(load):
            return sum(
                np.bincount(idx, weights=load.ravel() * w, minlength=z.size)
                for (idx, _), w in zip(dirs, weights)
            ).reshape(z.shape)

        # Start from the previous cycle. Flow gains 16 cells per cycle until it
        # spans the window, instead of forgetting everything further upstream.
        for _ in range(16):
            own = route(water)
            joint = yield own
            water = rain + (own if joint is None else joint)
        # Average over a fraction of the unresolved channel width. This
        # only smooths the incision forcing, never the material ledger.
        neighbours = sum(water.ravel()[idx] for idx, _ in dirs).reshape(z.shape)
        effective = np.maximum(0.68 * water + 0.04 * neighbours, river)
        power = np.sqrt(effective) * slope
        # Mobile cover consumes work first. Limit bed lowering to a fraction
        # of the available downstream drop to suppress alternating pits.
        channel = np.minimum(1, effective / 14.0) ** 1.7
        work = np.minimum.reduce(
            [
                np.full_like(z, column.limit),
                0.22 * r * slope,
                0.042 * r * power * (0.025 + channel)
                + 0.20 * r * np.maximum(0, slope - 0.65),
            ]
        )
        work = np.where(channel_cells, np.minimum(work, np.maximum(0, z - grade)), work)
        cover = fine + gravel
        lifted = np.minimum(
            cover, np.maximum(work * 2, np.minimum(0.18 * r * slope, 0.065 * r * power))
        )
        share = np.divide(lifted, cover, out=np.zeros_like(z), where=cover > 0)
        cut, small = column.cut(np.maximum(0, work - 0.5 * lifted), removed)
        removed += cut
        for k, (pool, fresh, runout) in enumerate(
            ((fine, small, 60.0), (gravel, cut - small, 22.0))
        ):
            generated[k] += fresh.sum()
            load = pool * share
            pool -= load
            load += fresh
            travel = -np.expm1(-runout * power)
            for i in range(6):
                received = route(load)
                joint = yield received
                export[k] += received[fixed].sum()
                received[fixed] = 0
                if joint is not None:
                    supply[k] += (joint - received)[active].sum()
                    received = joint * active
                load = received * travel if i < 5 else 0.0
                pool += received - load
        # Diffusive creep. Debit rock only after local mobile cover is exhausted.
        # Each downhill face receives a share proportional to height drop.
        creep = 0.0025 * sum(s / inv for s, (_, inv) in zip(slopes, dirs)).reshape(
            z.shape
        )
        creep = np.minimum(creep, np.maximum(0, column.limit - cut))
        mobile = fine + gravel
        lift = np.minimum(creep, mobile)
        take = np.divide(lift, mobile, out=np.zeros_like(z), where=mobile > 0)
        broken, dust = column.cut(creep - lift, removed)
        removed += broken
        downhill = sum(s / inv for s, (_, inv) in zip(slopes, dirs))
        for k, (pool, fresh) in enumerate(((fine, dust), (gravel, broken - dust))):
            load = pool * take
            pool -= load
            generated[k] += fresh.sum()
            share = (load + fresh).ravel() / np.where(downhill > 0, downhill, 1)
            received = sum(
                np.bincount(idx, weights=share * s / inv, minlength=z.size)
                for s, (idx, inv) in zip(slopes, dirs)
            ).reshape(z.shape)
            joint = yield received
            export[k] += received[fixed].sum()
            received[fixed] = 0
            if joint is not None:
                supply[k] += (joint - received)[active].sum()
                received = joint * active
            pool += received
        over = column.bed + motion - removed + fine + gravel - grade
        carried_off = np.minimum(fine + gravel, np.maximum(0, over)) * active
        part = np.divide(
            carried_off,
            fine + gravel,
            out=np.zeros_like(z),
            where=fine + gravel > 0,
        )
        for k, pool in enumerate((fine, gravel)):
            export[k] += (pool * part)[active].sum()
            pool -= pool * part
        # A river enters on a graded bed. Its load replaces what the current
        # removes there. The rest crosses the window in suspension.
        settled = np.minimum(
            feed, np.maximum(0, a["z"] - (column.bed - removed + fine + gravel))
        )
        upstream += settled.sum()
        for k, (pool, part) in enumerate(
            ((fine, a["fraction"]), (gravel, 1 - a["fraction"]))
        ):
            pool += settled * part
            supply[k] += (settled * part).sum()
        z = column.bed + motion - removed + fine + gravel
        if flood is not None:
            heights = yield z * mine
            if heights is not None:
                z = np.where(theirs, heights, z)
            # Floods run downhill from the river and thin out sideways. They
            # drop what the atlas settles here, up to the flood surface.
            level = np.where(wet, np.maximum(z, shore), z)
            for _ in range(4):
                own = flood.copy()
                for idx, inv in dirs:
                    reach = np.minimum(
                        level.ravel()[idx] - level.ravel(), 0
                    ) + stage.ravel()[idx] * (stage.ravel()[idx] > 0)
                    own = np.maximum(
                        own, (reach - FLOOD_SLOPE / inv).reshape(z.shape)
                    )
                own *= mine
                joint = yield own
                stage = own if joint is None else joint
            room = np.where(wet, np.maximum(0, shore + 0.5 - z), stage)
            gentle = np.where(wet, 1.0, np.exp(-slope / PLAIN))
            settled = np.minimum(room, a["settling"] * CYCLE_YEARS * gentle)
            settled *= mine & (stage > 0) & ~(channel_cells & ~wet)
            spread += settled.sum()
            for k, (pool, part) in enumerate(
                ((fine, a["fraction"]), (gravel, 1 - a["fraction"]))
            ):
                pool += settled * part
                supply[k] += (settled * part).sum()
            z = z + settled
        heights = yield z * mine
        if heights is not None:
            z = np.where(theirs, heights, z)
        # Deltas that rise above the water become land.
        dried = wet & (mine | theirs) & (z > shore + EMERGED)
        if dried.any():
            wet = wet & ~dried
            fixed = rim(wet)
            active = ~fixed
            shared = theirs & ~wet
            rain = a["rain"] * (active | shared)
        if step in save:
            snapshots[step] = z.copy()
    final = np.array([fine.sum(), gravel.sum()])
    np.testing.assert_allclose(
        initial + generated + supply, final + export, rtol=1e-10, atol=1e-8
    )
    np.testing.assert_allclose(
        (a["z"] + motion - z)[~theirs].sum(),
        (export - supply).sum(),
        rtol=1e-10,
        atol=1e-7,
    )
    assert np.min(fine) >= 0 and np.min(gravel) >= 0
    return dict(
        z=z,
        removed=removed,
        export=export * r * r,
        supply=supply * r * r,
        upstream=upstream * r * r,
        carried=feed.sum() * cycles * r * r,
        spread=spread * r * r,
        land=~wet,
        channel=channel_cells & ~wet,
        fine=fine,
        gravel=gravel,
        snapshots=snapshots,
        initial_rock=column.initial,
    )


SITES = {
    "volcan": (270000, 354000),
    "bassin": (370000, 758000),
    "massif": (298000, 730000),
}
MODES = ("uniform", "flat", "deformed")


def run(w, cx, cy, n=160, r=80, cycles=240):
    if cycles < 4:
        raise ValueError("need at least four cycles")
    a = inputs(w, cx, cy, n, r)
    checkpoints = sorted(set([1, cycles // 4, cycles // 2, cycles]))
    result = {**a, "cycles": cycles, "seed": w.seed, "checkpoints": checkpoints}
    for mode in MODES:
        col = Column(w, a, cycles, mode)
        d = evolve(a, col, cycles, checkpoints)
        frames = d.pop("snapshots")
        result[mode + "_frames"] = np.stack([frames[i] for i in checkpoints])
        for k, v in d.items():
            result[mode + "_" + k] = v
        print(cx, cy, mode, float(d["removed"].mean()), flush=True)
    return result


def merge(results, key):
    """Join the cells owned by each window. The outer rim is dropped."""
    n = len(next(iter(results.values()))[key]) - 2
    rows, cols = [1 + max(k[c] for k in results) for c in (0, 1)]
    out = np.empty((rows * n, cols * n))
    for (i, j), d in results.items():
        out[i * n : (i + 1) * n, j * n : (j + 1) * n] = d[key][1:-1, 1:-1]
    return out


def run_tiles(w, cx, cy, count, n=160, r=80, cycles=240):
    """Erode count x count joined windows. Rivers and sediment cross borders."""
    windows = neighbourhood(w, cx, cy, count, count, n, r)
    out = evolve_tiles(
        {k: (a, Column(w, a, cycles, "deformed"), None) for k, a in windows.items()},
        cycles,
    )
    for k, d in out.items():
        area = 1e-9  # m3 to km3
        print(
            k,
            "km3 out %.4f in %.4f river entrance %.4f floods %.4f of %.4f carried"
            % tuple(
                np.sum(d[name]) * area
                for name in ("export", "supply", "upstream", "spread", "carried")
            ),
        )
    result = {k: merge(out, k) for k in ("z", "removed", "fine", "gravel")}
    return result | dict(
        start=merge(windows, "z"),
        river=merge(windows, "river"),
        water=merge(windows, "outlet") > 0.5,
        land=merge(out, "land") > 0.5,
        channel=merge(out, "channel") > 0.5,
        tiles=count,
        cycles=cycles,
        r=r,
        seed=w.seed,
    )


if __name__ == "__main__":
    import argparse
    from terrain import Terrain

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas")
    parser.add_argument("--site", choices=SITES, default="volcan")
    parser.add_argument(
        "--at", type=float, nargs=2, metavar=("EAST", "NORTH"), help="centre in km"
    )
    parser.add_argument(
        "--step", type=int, default=80, choices=range(32, 251), metavar="32..250"
    )
    parser.add_argument("--cells", type=int, default=160)
    parser.add_argument("--cycles", type=int, default=240)
    parser.add_argument("--tiles", type=int, default=1, help="joined windows per side")
    args = parser.parse_args()
    w = Terrain(args.atlas)
    size = args.cells, args.step, args.cycles
    site, name = SITES[args.site], args.site
    if args.at:
        site = [v * 1000 for v in args.at]
        name = "site-%g-%g" % tuple(args.at)
    if args.tiles > 1:
        data = run_tiles(w, *site, args.tiles, *size)
    else:
        data = run(w, *site, *size)
    np.savez_compressed(name + ".npz", **data)
