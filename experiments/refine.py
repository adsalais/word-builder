"""On-demand equal-depth physical refinement of an engine NPZ atlas."""

import argparse
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
import numpy as np
import materials

UNIT = 1_000_000  # cubic millimetres x1000, i.e. millilitres
SIZE = 256
HALO = 4
RECIPE = "regional-v2"

FIELDS = (
    "z",
    "sediment",
    "erodibility",
    "permeability",
    "aquifer",
    "q",
    "river",
    "sea",
    "lake",
    "seed",
    "spacing",
)


def digest(data):
    h = sha256()
    for name in sorted(data):
        a = np.asarray(data[name])
        h.update(f"{name}:{a.dtype.str}:{a.shape}/".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def draw(seed, name, x, y):
    msg = f"{seed}/{name}/{x}/{y}".encode()
    return int.from_bytes(sha256(msg).digest()[:4], "big") / 2**32


def interpolate(a, x, y):
    """Fixed-order bilinear interpolation at fractional sample indices."""
    x = np.clip(x, 0, a.shape[1] - 1)
    y = np.clip(y, 0, a.shape[0] - 1)
    j = x.astype(int)
    i = y.astype(int)
    j1 = np.minimum(a.shape[1] - 1, j + 1)
    i1 = np.minimum(a.shape[0] - 1, i + 1)

    def row(k):
        return a[k, j] * (1 - (x - j)) + a[k, j1] * (x - j)

    return row(i) * (1 - (y - i)) + row(i1) * (y - i)


def noise(seed, h, d, x, y):
    wavelength = Fraction(8000 * h, 2**d)
    name = f"relief-band-{wavelength.numerator}-{wavelength.denominator}"
    x = (x + 0.5) / 8
    y = (y + 0.5) / 8
    u = int(x.min())
    v = int(y.min())
    table = np.array(
        [
            [2 * draw(seed, name, j, i) - 1 for j in range(u, int(x.max()) + 2)]
            for i in range(v, int(y.max()) + 2)
        ]
    )

    def smooth(t):
        f = t - np.floor(t)
        return np.floor(t) + f * f * (3 - 2 * f)

    return interpolate(table, smooth(x) - u, smooth(y) - v)


def subdivide(volume, rank):
    return volume // 4 + (rank < volume % 4)


def split_stock(parent, x, y):
    # Reconstruct a linear cover profile using opposite parents. Limit
    # deviations to keep each of the four children nonnegative even at cliffs.
    j, i = x // 2, y // 2
    v = parent[:, i, j]
    sx = (
        parent[:, i, np.minimum(j + 1, parent.shape[2] - 1)]
        - parent[:, i, np.maximum(0, j - 1)]
    )
    sy = (
        parent[:, np.minimum(i + 1, parent.shape[1] - 1), j]
        - parent[:, np.maximum(0, i - 1), j]
    )
    limit = v // 8
    dx = np.clip(np.sign(sx) * (abs(sx) // 32), -limit, limit)
    dy = np.clip(np.sign(sy) * (abs(sy) // 32), -limit, limit)
    return (
        subdivide(v, 2 * (y % 2) + x % 2)
        + (2 * (x % 2) - 1) * dx
        + (2 * (y % 2) - 1) * dy
    )


def total(a):
    return int(a.sum(dtype=object))


def transport(
    surface, stock, drive, weight, fraction, r, core, scour=None, profile=None
):
    """Integer volume transfers. Record outward flux on all four core edges."""
    scale = r * r * UNIT
    b = int(0.02 * r * scale)
    z = np.rint(surface * scale).astype(np.int64)
    stock = stock.copy()
    initial = stock.copy()
    converted = np.zeros_like(stock)
    edges = {side: [] for side in ("south", "north", "west", "east")}
    for _ in range(HALO):
        # A discontinuous veneer shields part of a coarse cell. Continuous
        # cover beyond the weathering depth prevents conversion entirely.
        exposed = np.clip(1 - stock.sum(0) / (0.15 * scale), 0, 1)
        budget = b * drive * weight / 1024 * exposed
        if profile is None:
            cut = np.rint(budget).astype(np.int64)
            fine = (cut * fraction + 500) // 1000
        else:
            thickness, fine_m = profile.cut(budget / scale, converted.sum(0) / scale)
            cut = np.rint(thickness * scale).astype(np.int64)
            fine = np.clip(np.rint(fine_m * scale).astype(np.int64), 0, cut)
        grains = np.stack([fine, cut - fine])
        converted += grains
        stock += grains
        delta = np.zeros_like(stock)
        for axis, sides in enumerate([("south", "north"), ("west", "east")]):
            drop = -np.diff(np.moveaxis(z, axis, 0), axis=0)
            g = np.moveaxis(stock, axis + 1, 1)
            donor = np.where(drop > 0, g[:, :-1], g[:, 1:])
            w = np.moveaxis(weight, axis, 0)
            threshold = np.rint(np.array([0.35, 0.60]) * r * scale).astype(np.int64)
            if scour is not None:
                water = np.moveaxis(scour, axis, 0)
                force = np.where(drop >= 0, water[:-1], water[1:])
                threshold = np.rint(
                    threshold[:, None, None] * (1 - 0.96 * force)
                ).astype(np.int64)
            else:
                threshold = threshold[:, None, None]
            wanted = np.maximum(abs(drop) - threshold, 0) // 16
            limited = np.minimum(np.minimum(wanted, donor // 4), b // 8)
            flux = np.sign(drop) * (limited * np.minimum(w[:-1], w[1:]) // 1024)
            out = np.moveaxis(delta, axis + 1, 1)
            out[:, :-1] -= flux
            out[:, 1:] += flux
            cutline, span = core[axis], core[1 - axis]
            blank = np.zeros((2, span.stop - span.start), dtype=np.int64)
            edges[sides[0]].append(
                -flux[:, cutline.start - 1, span] if cutline.start else blank
            )
            edges[sides[1]].append(
                flux[:, cutline.stop - 1, span].copy()
                if cutline.stop <= drop.shape[0]
                else blank
            )
        z += delta.sum(0)
        stock += delta
        assert stock.min() >= 0
    edges = {k: np.stack(v) for k, v in edges.items()}
    for grain in range(2):
        residual = stock[grain] - initial[grain] - converted[grain]
        assert (
            total(residual[core])
            + sum(total(face[:, grain]) for face in edges.values())
            == 0
        )
    assert np.abs(z / scale - surface).max() <= 4 * 0.02 * r + 1 / scale
    return z, stock, converted, edges


class Regions:
    extension = None
    bed_profile = None
    radius = HALO

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as src:
            self.data = {k: src[k] for k in FIELDS}
            materials.attach(src, self.data)
        a = self.data
        self.shape = a["z"].shape
        self.h = int(a["spacing"])
        self.seed = int(a["seed"])
        if self.h not in (2000, 4000, 8000) or any(
            v * self.h % 256000 for v in self.shape
        ):
            raise ValueError("unsupported engine grid")
        if (
            any(not np.isfinite(v).all() for v in a.values())
            or np.max(abs(a["z"])) > 30000
            or a["sediment"].min() < 0
            or a["sediment"].max() > 30000
        ):
            raise ValueError("atlas outside numeric bounds")
        self.key = sha256(
            (digest(a) + RECIPE + np.__version__).encode()
            + Path(__file__).read_bytes()
            + Path(materials.__file__).read_bytes()
        ).hexdigest()
        self.wet = np.clip(a["aquifer"] / (50 + 175 * a["permeability"]), 0, 1)
        self.protected = (a["sea"] | a["lake"] | a["river"]).astype(float)
        base = np.rint(a["sediment"] * (self.h**2 * UNIT)).astype(np.int64)
        # M0 exports one mobile stock. Allocate a reproducible grain mixture.
        fine = np.rint(base * a["cover_fines"]).astype(np.int64)
        self.base = np.stack([fine, base - fine])

    @property
    def n(self):
        """Side of a square atlas. Several demos only support those."""
        if self.shape[0] != self.shape[1]:
            raise ValueError("needs a square world, build one with --size 1024 1024")
        return self.shape[0]

    def window(self, d, x0, y0, width, height):
        """Reconstruct only the ancestors needed for this rectangle."""
        n, m = (v << d if 0 <= d <= 6 else 0 for v in self.shape)
        if not (
            0 <= x0 < x0 + width <= m
            and 0 <= y0 < y0 + height <= n
            and max(width, height) <= 1024
        ):
            raise ValueError("invalid depth or rectangle")
        if not d:
            s = np.s_[y0 : y0 + height, x0 : x0 + width]
            return dict(z=self.data["z"][s], stock=self.base[:, s[0], s[1]])
        left, bottom = max(0, x0 - self.radius), max(0, y0 - self.radius)
        right, top = min(m, x0 + width + self.radius), min(n, y0 + height + self.radius)
        core = (
            slice(y0 - bottom, y0 - bottom + height),
            slice(x0 - left, x0 - left + width),
        )
        x = np.arange(left, right)[None, :]
        y = np.arange(bottom, top)[:, None]
        px, py = max(0, left // 2 - 1), max(0, bottom // 2 - 1)
        parent = self.window(
            d - 1,
            px,
            py,
            min(m // 2, (right + 1) // 2 + 1) - px,
            min(n // 2, (top + 1) // 2 + 1) - py,
        )
        coarse = interpolate(
            parent["z"], (x + 0.5) / 2 - 0.5 - px, (y + 0.5) / 2 - 0.5 - py
        )
        stock = split_stock(parent["stock"], x - 2 * px, y - 2 * py)
        r = self.h / 2**d
        bx, by = (x + 0.5) / 2**d - 0.5, (y + 0.5) / 2**d - 0.5

        def control(field):
            return interpolate(field, bx, by)

        soft = np.clip((control(self.data["erodibility"]) - 0.2) / 1.5, 0, 1)
        # Bilinear atlas coverage gives a common protection field across jobs.
        activity = np.clip(1 - 2 * control(self.protected), 0, 1)
        weight = np.rint(1024 * activity).astype(np.int64)
        drive = np.minimum(
            1,
            np.sqrt(np.maximum(0, control(self.data["q"])) / 500000)
            * control(self.wet),
        ) * (0.25 + 0.75 * soft)
        fraction = np.rint(1000 * control(self.data["mat_fines"])).astype(np.int64)
        predictor = (
            coarse
            + noise(self.seed, self.h, d, x, y) * r * (0.05 - 0.025 * soft) * activity
        )
        extra = {}
        scour = None
        if self.extension is not None:
            predictor, drive, weight, fraction, scour, extra = self.extension(
                d, x, y, coarse, drive, soft, activity, control
            )
        profile = None
        if self.bed_profile is not None and np.any(weight):
            profile = self.bed_profile(
                x, y, r, predictor - stock.sum(0) / (r * r * UNIT)
            )
        volume, final, converted, edges = transport(
            predictor, stock, drive, weight, fraction, r, core, scour, profile
        )

        def grains(a):
            return a[:, core[0], core[1]].copy()

        delta = grains(final - stock)
        rock = -grains(converted).sum(0)
        difference = rock + delta.sum(0)
        scale = r * r * UNIT
        return dict(
            z=volume[core] / scale,
            stock=grains(final),
            parent=coarse[core].copy(),
            predictor=predictor[core].copy(),
            change=difference / scale,
            delta=delta,
            rock=rock,
            bounds=np.array([d, x0, y0, width, height]),
            spacing=np.array(r),
            **{name: value[core].copy() for name, value in extra.items()},
            **edges,
        )

    def tile(self, d, x, y, cache=None):
        if not 1 <= d <= 6 or not (
            0 <= x < (self.shape[1] << d) // SIZE
            and 0 <= y < (self.shape[0] << d) // SIZE
        ):
            raise ValueError("node outside atlas")
        if cache is None:
            return self.window(d, SIZE * x, SIZE * y, SIZE, SIZE)
        target = Path(cache) / self.key / f"{d}-{x}-{y}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as f:
                node = dict(f)
            checksum = str(node.pop("checksum"))
            if checksum != digest(node) or list(node["bounds"]) != [
                d,
                SIZE * x,
                SIZE * y,
                SIZE,
                SIZE,
            ]:
                raise ValueError("regional checksum or address mismatch")
            return node
        node = self.tile(d, x, y)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            try:
                np.savez_compressed(tmp, checksum=digest(node), **node)
            except Exception:
                os.unlink(tmp.name)
                raise
        os.replace(tmp.name, target)
        return node


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("atlas")
    parser.add_argument("depth", type=int)
    parser.add_argument("x", type=int)
    parser.add_argument("y", type=int)
    parser.add_argument("--cache", default="regions")
    args = parser.parse_args()
    start = perf_counter()
    world = Regions(args.atlas)
    tile = world.tile(args.depth, args.x, args.y, args.cache)
    print(
        json.dumps(
            dict(
                world=world.key,
                node=digest(tile),
                spacing=float(tile["spacing"]),
                seconds=perf_counter() - start,
                changed=int(np.count_nonzero(tile["change"])),
                max_change=float(abs(tile["change"]).max()),
            )
        )
    )


if __name__ == "__main__":
    main()
