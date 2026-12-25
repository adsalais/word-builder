"""Spend a bounded erosion budget through ordered, deformed geological beds."""

import numpy as np
from materials import LUT
import deposition
from refine import interpolate
import strata


class Profile:
    def __init__(self, base, alteration, limit):
        self.base = base
        self.alteration = alteration
        self.limit = limit
        self.beds = []
        self.inherited = None

    def add(self, top, bottom, rock):
        # PERF (Rust) Store intersections only within reach of this window.
        # These arrays can be shared by all four transport passes.
        idx = np.flatnonzero((bottom > 0) & (top < self.limit) & (bottom > top))
        if idx.size:
            self.beds.append(
                (
                    idx,
                    np.broadcast_to(bottom, self.base.shape).ravel()[idx],
                    None
                    if rock is None
                    else np.broadcast_to(rock, self.base.shape).ravel()[idx],
                )
            )

    def cut(self, work, removed):
        """Work in metres of ideal soft material, removed in metres of bedrock."""
        # Sorted, contiguous intervals, including any inherited rock above a
        # recorded bed. A thin unit cannot consume the whole pulse by itself.
        left = np.asarray(work, dtype=float).copy().ravel()
        cursor = np.broadcast_to(removed, self.base.shape).astype(float).flatten()
        fines = np.zeros_like(left)
        alt = self.alteration.ravel()
        for idx, bottom, rock in self.beds:
            if rock is None:
                rock = self.inherited(cursor.reshape(self.base.shape)).ravel()[idx]
            rate = efficiency(rock, alt[idx])
            take = np.minimum(left[idx] * rate, np.maximum(0, bottom - cursor[idx]))
            cursor[idx] += take
            left[idx] = np.maximum(0, left[idx] - take / rate)
            fines[idx] += take * LUT["fines"][rock]
        base = (
            self.base
            if self.inherited is None
            else self.inherited(cursor.reshape(self.base.shape))
        )
        last = left * efficiency(base.ravel(), alt)
        fines += last * LUT["fines"][base.ravel()]
        amount = (cursor + last).reshape(self.base.shape) - removed
        return amount, np.minimum(amount, fines.reshape(self.base.shape))


def efficiency(rock, alteration):
    # Dimensionless calibration, bounded by one so no pass exceeds its halo budget.
    return 1 - 0.88 * LUT["strength"][rock] * (1 - 0.36 * alteration)


def build(world, x, y, bed, limit, dynamic=False):
    """Freeze the column geometry at the start of this local erosion sequence."""
    a = world.data
    bx, by = x / world.h - 0.5, y / world.h - 0.5

    def at(k):
        return interpolate(a[k], bx, by)

    args = tuple(
        at(k) for k in ("datum", "paleo", "folds", "cap_base", "cap_depth", "hot_depth")
    )

    def inherited(z):
        return strata.volume(
            world.seed, x, y, z, *args, a["sea_datum"], implicit_cap=False
        )[0]

    profile = Profile(inherited(bed), at("alteration"), limit)
    if dynamic:
        profile.inherited = lambda removed: inherited(bed - removed)
    events = deposition.local_events(a, bx, by)
    if not events:
        return profile
    # Positive depth points down from the local rock surface. The atlas roof
    # stays fixed when a storm removes material, including on an uplifted flank.
    depth = bed - (at("z") - at("sediment"))
    roof = depth
    for _, thickness, source in deposition.intervals(events, interpolate):
        profile.add(depth, depth + thickness, deposition.ROCK[source])
        depth = depth + thickness
        if np.all(depth >= limit):
            break
    # A neighbouring tile may contain events outside this point's support.
    # Only insert an upper inherited interval where a real stack is present.
    if np.any((depth > roof) & (roof > 0)):
        layers = profile.beds
        profile.beds = []
        profile.add(
            np.zeros_like(depth),
            np.where(depth > roof, roof, 0.0),
            None if dynamic else profile.base,
        )
        profile.beds.extend(layers)
    profile.base = inherited(bed - np.where(depth > roof, np.maximum(0, depth), 0.0))
    return profile
