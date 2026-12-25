"""Basin-scale water, sediment, outlet and age sensitivity on fixed catchments."""

import contextlib
import io
import bisect
from dataclasses import dataclass
import numpy as np
from lake_probe import basins
from relief_probe import CORE, H, run, field, rainfall
from offline_probe import OUT, color
from PIL import Image, ImageDraw, ImageFont

A = H**2
YEARS = 1600


@dataclass
class Basin:
    cells: np.ndarray
    outlet: int
    target: int
    level: float
    rain: float
    recharge: float
    age: int
    unit: int
    beds: list
    prefix: list
    cell_area: float = A

    def volume(self, h):
        i = bisect.bisect_left(self.beds, h)
        return max(0.0, h * i - self.prefix[i]) * self.cell_area

    def height(self, v):
        # Invert piecewise-linear storage for the original sorted bed.
        lo, hi = 1, len(self.beds)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.beds[mid] * mid - self.prefix[mid] >= v / self.cell_area:
                hi = mid
            else:
                lo = mid + 1
        return (self.prefix[lo] + v / self.cell_area) / lo


def network(seed, data, spacing=H, margin=16000):
    A = spacing**2
    stride = max(1, 500 // spacing)
    z, sea, lake, idx, r, depth, area, q = data
    groups = basins(lake)
    ids = np.full(z.size, -1, int)
    for k, g in enumerate(groups):
        ids[g] = k
    # Assign every dry cell to the first depression it reaches.
    first = ids.tolist()
    rec = r.tolist()
    for i in idx[::-1].tolist():
        if first[i] == -1:
            first[i] = first[rec[i]]
    first = np.array(first)

    def avg(a):
        return a.reshape(len(z) // stride, stride, len(z) // stride, stride).mean(
            (1, 3)
        )

    rain = (
        rainfall(avg(np.where(sea, 0, z)), avg(sea) >= 0.5, max(500, spacing))
        .repeat(stride, 0)
        .repeat(stride, 1)
    )
    local = (
        np.where(~(lake | sea), 0.7 * np.maximum(0, rain - 0.02 * (23 - 0.0065 * z)), 0)
        * A
    )
    supply = np.bincount(first + 1, local.ravel(), minlength=len(groups) + 1)[1:]
    assert np.isclose(supply.sum(), local.ravel()[first >= 0].sum())
    rank = np.full(z.size, z.size)
    rank[idx] = np.arange(len(idx))
    grid = (np.arange(len(z)) + 0.5) * spacing - margin
    x, y = np.meshgrid(grid, grid)
    rock = field(seed, 809, x, y, 8500)
    times = field(seed, 810, x, y, 16000)
    nodes = []
    for k, g in enumerate(groups):
        # First flood entry, then bypass any equal-height reentry.
        p = g[rank[g].argmax()]
        out = r[p]
        assert not lake.flat[out]
        j = out
        level = float(z.flat[p] + depth.flat[p])
        while not sea.flat[j] and z.flat[j] + depth.flat[j] >= level - 1e-8:
            j = r[j]
        target = first[j]
        vals = np.sort(z.flat[g])
        anchor = g[z.flat[g].argmin()]
        age = (200, 800, 1600)[np.searchsorted([-0.2, 0.2], times.flat[anchor])]
        unit = int(np.searchsorted([-0.25, 0.25], rock.flat[anchor]))
        nodes.append(
            Basin(
                g,
                out,
                target,
                level,
                float(rain.flat[g].sum() * A),
                supply[k],
                age,
                unit,
                vals.tolist(),
                np.r_[0.0, np.cumsum(vals)].tolist(),
                A,
            )
        )
    order = sorted(range(len(nodes)), key=lambda i: -nodes[i].level)
    assert all(b.target < 0 or nodes[b.target].level < b.level for b in nodes)
    return nodes, order, local


def evolve(net, variant, dt=25, history=None):
    nodes, order, _ = net
    steps = YEARS // dt
    water = np.zeros((len(nodes), steps))
    solid = np.zeros_like(water)
    outflows = np.zeros(len(nodes))
    # Inputs include initial storage at basin activation. External losses
    # are tracked separately from transfers between basins.
    W = np.zeros(6)  # initial, runoff+rain, evaporation, deep drainage, export, final
    S = np.zeros(4)  # external sediment, sill rock, exported, stored
    states = {}
    for k in order:
        b = nodes[k]
        A = b.cell_area
        age = {"young": 200, "old": 1600}.get(variant, b.age)
        begin = (YEARS - age) // dt
        level = b.level
        v = b.volume(level)
        fill = 0.0
        slope = (0.55, 1.0, 1.4)[b.unit]
        leak = (
            (0.015, 0.25, 1.3)[b.unit]
            if variant not in ("sealed", "sealed-fixed")
            else 0
        )
        W[0] += v
        rate = 0 if variant == "clear" else 0.002
        incoming = b.rain + b.recharge
        W[1] += YEARS * incoming
        S[0] += YEARS * b.recharge * rate
        water[k] += incoming * dt
        solid[k] += rate * b.recharge * dt
        for t in range(begin, steps):
            # Settling raises the deepest bed first. Surplus solids pass on.
            space = max(0, b.volume(level) - fill)
            retained = min(space, solid[k, t]) if variant != "clear" else 0
            fill += retained
            solid[k, t] -= retained
            pool = v + water[k, t]
            capacity = max(0, b.volume(level) - fill)

            # Implicit losses proportional to the wetted bed. A linear ramp
            # over the first metre prevents a tiny pond losing a full year's
            # demand in a single dry step.
            def wetted(vol):
                if vol <= 0:
                    return 0.0
                h = b.height(vol + fill)
                return min(vol, max(0.0, vol + fill - b.volume(h - 1)))

            loss_rate = (0.65 + leak) * dt
            maxloss = loss_rate * wetted(capacity)
            if pool >= capacity + maxloss:
                loss = maxloss
                v = capacity
            else:
                lo, hi = 0.0, min(pool, capacity)
                for _ in range(32):
                    mid = (lo + hi) * 0.5
                    if mid + loss_rate * wetted(mid) > pool:
                        hi = mid
                    else:
                        lo = mid
                v = (lo + hi) * 0.5
                loss = pool - v
            W[2] += loss * 0.65 / (0.65 + leak)
            W[3] += loss * leak / (0.65 + leak)
            overflow = max(0.0, pool - v - loss)
            # Only sustained overflow incises the sill. Stop above sea and
            # the aggraded lake floor. Cut volume enters the downstream load.
            if overflow > 0 and variant not in ("fixed", "sealed-fixed"):
                floor = max(0.5, b.height(fill))
                cut = min(
                    max(0.0, level - floor),
                    dt * 0.025 * slope * min(1.5, (overflow / dt / 2e7) ** 0.4),
                )
                level -= cut
                S[1] += cut * A
                solid[k, t] += cut * A
                keep = max(0.0, b.volume(level) - fill)
                overflow += max(0.0, v - keep)
                v = min(keep, v)
            water[k, t] = overflow
            if history is not None:
                history.append((dt * (t + 1), v / A, fill / A))
        states[k] = (b.height(fill), b.height(v + fill), level, fill)
        outflows[k] = water[k, -1] / dt
        W[5] += v
        S[3] += fill
        if b.target >= 0:
            water[b.target] += water[k]
            solid[b.target] += solid[k]
        else:
            W[4] += water[k].sum()
            S[2] += solid[k].sum()
    assert np.all(W >= 0) and np.all(S >= 0)
    assert np.isclose(W[:2].sum(), W[2:].sum(), rtol=1e-10)
    assert np.isclose(S[:2].sum(), S[2:].sum(), rtol=1e-10)
    return states, outflows, W, S


def report(seed, data):
    z, sea, lake, idx, r, depth, area, q = data
    net = network(seed, data)
    print(
        seed,
        "initial open km2 %.3f wet km2 %.3f"
        % ((depth[CORE] > 1.5).sum() / 64, (depth[CORE] > 0.01).sum() / 64),
    )
    print(
        "seed",
        seed,
        "basins",
        len(net[0]),
        "initial lake pct %.3f" % (lake[CORE].mean() * 100),
    )
    for variant, dt in [
        ("combined", 25),
        ("clear", 25),
        ("fixed", 25),
        ("sealed", 25),
        ("sealed-fixed", 25),
        ("young", 25),
        ("old", 25),
        ("combined", 10),
    ]:
        states, outflows, W, S = evolve(net, variant, dt)
        bed = z.copy()
        water = np.zeros_like(z)
        cuts = []
        for k, b in enumerate(net[0]):
            floor, h, sill, deposit = states[k]
            g = b.cells
            bed.flat[g] = np.maximum(bed.flat[g], floor)
            water.flat[g] = np.maximum(0, h - bed.flat[g])
            cuts.append(b.level - sill)
        assert np.isclose((bed - z).sum() * A, S[3], rtol=1e-8)
        assert np.isclose(water.sum() * A, W[5], rtol=1e-8)
        deep = water > 1.5
        marsh = (water > 0.01) & ~deep
        plain = lake & (bed - z > 0.1) & (water <= 0.01)
        exposed = lake & ~(deep | marsh | plain)
        print(
            variant,
            dt,
            "open wetland filled exposed km2",
            *("%.2f" % (m[CORE].sum() / 64) for m in (deep, marsh, plain, exposed)),
            "max cut m %.2f stored Mm3 %.2f leakage Mm3 %.2f"
            % (max(cuts), S[3] / 1e6, W[3] / 1e6),
        )
        if variant == "combined" and dt == 25:
            assert np.array_equal(deep | marsh | plain | exposed, lake)
            cells = CORE
            result = (
                z[cells],
                sea[cells],
                lake[cells],
                deep[cells],
                marsh[cells],
                plain[cells],
                exposed[cells],
            )
            print("water Mm3", *("%.3f" % (v / 1e6) for v in W))
            print("solids Mm3", *("%.3f" % (v / 1e6) for v in S))
    return result


def fixture():
    # One 3 m deep cell with an unchanging sill, ample inflow and fine sediment.
    b = Basin(np.array([0]), 0, -1, 103, 0, A, 1600, 0, [100.0], [0.0, 100.0])
    history = []
    evolve(([b], [0], None), "fixed", history=history)
    for yr in (25, 750, 1500, 1600):
        age, depth, fill = history[yr // 25 - 1]
        assert np.isclose(fill, min(3, yr * 0.002)) and np.isclose(fill + depth, 3)
        print(
            "fixed sill fixture year %d depth %.2f m fill %.2f m" % (age, depth, fill)
        )


def plot(rows):
    im = Image.new("RGB", (1490, 1440), "#0c2334")
    d = ImageDraw.Draw(im)

    def label(x, y, t, size=19, ink="#edf5ee"):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default()
        d.text((x, y), t, font=font, fill=ink)

    label(32, 16, "How lake basins change", 32)
    label(
        33,
        62,
        "64 km square   /   North up   /   Three starting terrains   /   Fixed catchments within each column",
        18,
        "#b3cbd2",
    )
    for j, (seed, panels) in enumerate(rows):
        z, sea, lake, deep, marsh, plain, exposed = panels
        dy, dx = np.gradient(z, 125)
        shade = (dy - dx) / np.sqrt(0.085 + dx * dx + dy * dy)
        a = color(
            z,
            [0, 100, 300, 520, 800, 1200],
            [
                (92, 151, 117),
                (125, 168, 113),
                (177, 191, 126),
                (217, 192, 132),
                (185, 137, 93),
                (155, 124, 111),
            ],
        )
        a *= np.clip(0.97 + 0.39 * shade, 0.51, 1.32)[:, :, None]
        a[sea] = [24, 67, 96]
        a[lake] = [72, 186, 223]
        b = a.copy()
        b[marsh] = [42, 222, 147]
        b[plain] = [250, 205, 88]
        b[exposed] = [207, 151, 114]
        x = 34 + 482 * j
        label(
            x, 106, f"Seed {seed}    /    Initial footprint {lake.sum() / 64:.1f} km²"
        )
        label(
            x,
            620,
            f"After evolution    /    Wet area {(deep | marsh).sum() / 64:.1f} km²",
        )
        for y, arr in [(145, a), (660, b)]:
            panel = Image.fromarray(arr[::-1].clip(0, 255).astype("uint8"))
            im.paste(panel.resize((456, 456), Image.Resampling.LANCZOS), (x, y))
        # A matched 16 km window centered on the largest local change.
        change = (plain | marsh | exposed).astype(int)
        sums = np.pad(change, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        window = (
            sums[128:, 128:]
            + sums[:-128, :-128]
            - sums[128:, :-128]
            - sums[:-128, 128:]
        )
        # Break tied windows by favoring changes near the middle.
        ys, xs = np.where(window == window.max())
        centers = (
            window[ys, xs]
            + sums[ys + 96, xs + 96]
            + sums[ys + 32, xs + 32]
            - sums[ys + 32, xs + 96]
            - sums[ys + 96, xs + 32]
        )
        best = centers.argmax()
        cy, cx = ys[best], xs[best]
        box = (cx, 384 - cy, cx + 128, 512 - cy)
        for k, arr in enumerate((a, b)):
            crop = Image.fromarray(arr[::-1].clip(0, 255).astype("uint8")).crop(box)
            im.paste(
                crop.resize((219, 219), Image.Resampling.NEAREST), (x + k * 237, 1134)
            )
        d.rectangle(
            (
                x + cx * 456 / 512,
                660 + (384 - cy) * 456 / 512,
                x + (cx + 128) * 456 / 512,
                660 + (512 - cy) * 456 / 512,
            ),
            outline="white",
            width=1,
        )
    for x, col, name in [
        (34, "#48badf", "Open water"),
        (310, "#2ade93", "Shallow wetland candidate"),
        (701, "#facd58", "Sediment plain candidate"),
        (1090, "#cf9772", "Other exposed bed"),
    ]:
        d.rectangle((x, 1371, x + 20, 1391), fill=col)
        label(x + 29, 1368, name, 18)
    label(
        34,
        1403,
        "Bottom pairs show 16 km details before and after. Colors indicate model states, not observed vegetation.",
        16,
        "#b3cbd2",
    )
    im.save(OUT / "lake-history.png")


if __name__ == "__main__":
    fixture()
    rows = []
    for seed in (7, 42, 137):
        with contextlib.redirect_stdout(io.StringIO()):
            data = run(seed)
        rows.append((seed, report(seed, data)))
    plot(rows)
