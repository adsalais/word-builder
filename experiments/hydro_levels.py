"""Nested storm passes on world-aligned cells. Lengths in mm, stores in m."""

import numpy as np
from glacial_relief import surface
from refine import interpolate
import runoff
from materials import LUT

SIZES = (32000, 8000, 2000, 500, 100)
PULSES = (2, 2, 1, 1, 2)
STEPS = (12, 10, 8, 6, 16)
STORES = (
    "ponded",
    "incision",
    "alluvium",
    "gravel",
    "rain_input",
    "infiltrated",
    "to_water",
    "runoff",
    "hydraulic_load",
    "water_exchange",
    "sediment_exchange",
)


def prolong(a, x, y, factor):
    """Conservative quadratic B-spline remap of cell-average thicknesses.

    Child coordinates relative to parent origin. The symmetric stencil spreads
    each parent over neighbours. Its columns sum to factor per axis over all
    children. Identical linear weights preserve local budget identities.
    """

    def axis(values, indices):
        i, r = np.divmod(indices, factor)
        t = (r + 0.5) / factor - 0.5
        return (
            0.5 * (0.5 - t) ** 2 * values[:, np.maximum(i - 1, 0)]
            + (0.75 - t * t) * values[:, i]
            + 0.5 * (0.5 + t) ** 2 * values[:, np.minimum(i + 1, values.shape[1] - 1)]
        )

    # PERF (Rust): Check the cost of strided reads and intermediate buffers. Compare
    # tiled separable filtering with direct 3 by 3 sampling at the same precision.
    return axis(axis(a, x).T, y).T.copy()


def inherited(world, x, y, marine=False, level=4):
    """Return coarse event state for a child patch, independently of request order."""
    parent = SIZES[level - 1]
    factor = parent // SIZES[level]
    # Include one parent cell for the transfer kernel and the full D8 halo.
    halo = 2 * STEPS[level - 1] + 1

    def axis(t, cells):
        # Mirror the transfer kernel at the physical boundary. The last
        # edge vertex belongs to the final interior cell.
        limit = cells * world.h * 1000
        coord = np.minimum(t, limit - 1)
        first = max(0, coord[0] // parent - halo)
        last = min(limit // parent - 1, coord[-1] // parent + halo)
        mid = np.arange(first, last + 1) * parent + parent // 2
        return mid, (coord - first * parent) // SIZES[level]

    px, ix = axis(x, world.shape[1])
    py, iy = axis(y, world.shape[0])
    a = world.sample(px, py, parent, bank_margin=3.0)

    def field(name):
        return (surface if name == "ice" else interpolate)(
            world.data[name],
            px[None, :] / (1000 * world.h) - 0.5,
            py[:, None] / (1000 * world.h) - 0.5,
        )

    z = a["z"]
    if marine:
        a["water"] = np.maximum(a["water"], 0.0)
    prev = (
        inherited(world, px, py, marine, level - 1)
        if level > 1
        else {k: np.zeros_like(z) for k in STORES}
    )
    # Coarse passes evolve only the substrate and mobile alluvial cover.
    # Detailed weathering and gravity are evaluated once, at 10 cm.
    bed = z - prev["incision"]
    soil = dict(
        z=bed + prev["alluvium"],
        bedrock=bed,
        fines=prev["alluvium"] - prev["gravel"],
        gravel=prev["gravel"],
    )
    out = runoff.event(
        soil,
        field("rain"),
        field("permeability"),
        a["resistance"],
        a["water"],
        a["velocity"],
        field("ice") > 1,
        steps=STEPS[level - 1],
        cell=parent * 0.001,
        initial=prev["ponded"],
        pulses=PULSES[level - 1],
        regional=True,
        gravel_fraction=1 - LUT["fines"][a["lithology"]]
        if "lithology" in a
        else 1 - field("mat_fines")
        if "mat_fines" in world.data
        else 0.0,
    )
    total = accumulate(prev, out)
    total["alluvium"] = out["fines"] + out["gravel"]
    return {k: prolong(total[k], ix, iy, factor) for k in STORES}


def accumulate(prev, out):
    for k in STORES:
        if k not in ("ponded", "alluvium", "gravel"):
            out[k] += prev[k]
    return out


def finish(world, x, y, marine, a, soil, rain, permeability, ice):
    prev = inherited(world, x, y, marine)
    before = soil["z"]
    fine = soil["fines"] + prev["alluvium"] - prev["gravel"]
    gravel = soil["gravel"] + prev["gravel"]
    bed = soil["bedrock"] - prev["incision"]
    start = dict(z=bed + fine + gravel, bedrock=bed, fines=fine, gravel=gravel)
    out = runoff.event(
        start,
        rain,
        permeability,
        a["resistance"],
        a["water"],
        a["velocity"],
        ice > 1,
        initial=prev["ponded"],
        pulses=PULSES[-1],
        steps=STEPS[-1],
        gravel_fraction=1 - LUT["fines"][a["lithology"]]
        if "lithology" in a
        else 1
        - interpolate(
            world.data["mat_fines"],
            x[None, :] / (1000 * world.h) - 0.5,
            y[:, None] / (1000 * world.h) - 0.5,
        )
        if "mat_fines" in world.data
        else 0.0,
    )
    out["pre_rain"] = before
    out["regional_change"] = prev["alluvium"] - prev["incision"]
    out["regional_water"] = prev["ponded"]
    return accumulate(prev, out)
