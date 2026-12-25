"""Finite-volume surface mantle on a 10 cm lattice. Thicknesses in metres."""

import numpy as np
from glacial_relief import surface
import runoff
import hydro_levels

STEPS = 8
HALO = 2 * STEPS
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))


def evolve(
    z,
    hard,
    joint,
    rain,
    sediment,
    debris,
    clasts,
    wet,
    steps=STEPS,
    frozen=False,
    material=None,
):
    """Weather substrate, segregate grain sizes and transfer downslope.

    The initial cover partitions existing height. One iteration reads at most
    two cells away (a donor compares all its neighbours). No boundary export.
    """
    moisture = rain / (1 + rain)
    supply = -np.expm1(-sediment / 4 - debris / 85)
    mantle = (0.014 + 0.15 * supply + 0.024 * moisture) * np.exp(-clasts * 9)
    mantle = np.where(frozen, 0.0, mantle)
    gravel = mantle * (0.22 + 0.43 * hard + 0.18 * joint)
    threshold_gravel = 0.69
    yield_fine = 0.7 - 0.5 * hard
    susceptibility = 1.0
    if material is not None:
        gravel = mantle * (1 - material("cover_fines"))
        threshold_gravel = material("talus_limit")
        yield_fine = material("mat_fines")
        cold = np.clip(material("glacial_cut") / 60, 0, 1)
        susceptibility = 0.48 + 0.85 * (
            (1 - cold) * material("mat_chemical") + cold * material("mat_frost")
        )
    fines = mantle - gravel
    bed = z - mantle
    rate = (
        0.005
        * (0.23 + 0.77 * moisture)
        * (0.24 + 0.76 * (1 - hard))
        * (1 + joint)
        * susceptibility
        * (~wet)
    )
    total = np.zeros_like(z)
    sent = np.zeros_like(z)
    for _ in range(steps):
        broken = rate * np.exp(-7 * (gravel + fines))
        bed -= broken
        total += broken
        coarse = broken * (1 - yield_fine)
        gravel += coarse
        fines += broken - coarse
        surface = bed + gravel + fines
        slope = np.zeros_like(z)
        dest = np.full(z.shape, -1, dtype=np.int8)
        # PERF (Rust): Full-grid shifts may be bandwidth bound. Compare a tiled stencil
        # with one-cell ghost borders and keep the same tie order.
        for k, (dy, dx) in enumerate(DIRECTIONS):
            s = (surface - np.roll(surface, (-dy, -dx), (0, 1))) * (
                10 / np.hypot(dy, dx)
            )
            if dy:
                s[-1 if dy > 0 else 0, :] = 0
            if dx:
                s[:, -1 if dx > 0 else 0] = 0
            take = s > slope
            dest[take] = k
            np.maximum(slope, s, out=slope)
        # Washout moves fines on gentler slopes. Coarse fragments need failure.
        for pool, threshold in (
            (fines, 0.31 - 0.23 * moisture),
            (gravel, threshold_gravel),
        ):
            flux = np.minimum(0.43 * pool, 0.018 * np.maximum(0, slope - threshold))
            flux[wet] = 0
            sent += flux
            pool -= flux
            for k, step in enumerate(DIRECTIONS):
                pool += np.roll(np.where(dest == k, flux, 0.0), step, (0, 1))
    return dict(
        z=bed + gravel + fines,
        bedrock=bed,
        fines=fines,
        gravel=gravel,
        weathered=total,
        transport=sent,
        initial_cover=mantle,
    )


def sample(world, x, y, marine=False):
    """Regular 10 cm patch, including the complete dependency halo."""
    from refine import interpolate, noise

    if not all(len(axis) and np.all(np.diff(axis) == 100) for axis in (x, y)):
        raise ValueError("expected contiguous 100 mm axes")
    halo = HALO + runoff.HALO
    x = np.arange(-halo, len(x) + halo) * 100 + x[0]
    y = np.arange(-halo, len(y) + halo) * 100 + y[0]
    a = world.sample(x, y, bank_margin=3.0)
    u, v = x[None, :] / 1000, y[:, None] / 1000

    from materials import LUT

    def field(name):
        if name in ("mat_fines", "mat_chemical", "mat_frost") and "lithology" in a:
            return LUT[name[4:]][a["lithology"]]
        return interpolate(world.data[name], u / world.h - 0.5, v / world.h - 0.5)

    from outcrops import blocks

    if np.isfinite(a["water"]).any():
        bank = np.clip(
            1 - np.maximum((a["z"] - a["water"]) / 0.21, (a["water"] - a["z"]) / 0.78),
            0,
            1,
        )
        gravel = blocks(u, v, world.seed + 850, 0.76, 0.58) * 0.57 * bank
        a["z"] += (
            bank
            * (
                0.37 * noise(world.seed, world.h, 12, u / 0.81, v / 0.81)
                + 0.052 * noise(world.seed, world.h, 13, u / 0.12, v / 0.12)
            )
            + gravel
        )
        a["clasts"] += gravel
    if marine:
        a["water"] = np.maximum(a["water"], 0.0)
    ice = surface(world.data["ice"], u / world.h - 0.5, v / world.h - 0.5)
    lava = field("cap_depth")
    exposed = np.clip(lava / 350, 0, 1) * np.exp(-field("sediment") * 0.5)
    if exposed.max() > 0:
        rough = noise(world.seed, world.h, 12, u / 0.52, v / 0.52)
        a["z"] += exposed * (0.19 * rough - 0.12 * np.exp(-abs(rough) * 17))
    if exposed.max() > 0.25:
        crust = np.maximum(exposed - 0.25, 0) * (a["z"] > a["water"])
        fragments = crust * (
            blocks(u, v, world.seed + 97, 3.8, 0.63)
            + blocks(u, v, world.seed + 98, 1.1, 0.76) * 0.88
        )
        a["z"] += fragments
        a["clasts"] += fragments
    if ice.max() > 0:
        a["z"] = ice_surface(world, u, v, a["z"], ice, True)
        a["clasts"] *= np.clip(1 - ice / 4, 0, 1)
    wet = (a["water"] >= a["z"]) | (ice > 1)
    before = a["z"]
    fields = evolve(
        before,
        a["resistance"],
        a["fracture"],
        field("rain"),
        field("sediment"),
        field("colluvium"),
        a["clasts"],
        wet,
        frozen=ice > 1,
        material=field,
    )
    fields.update(
        hydro_levels.finish(
            world, x, y, marine, a, fields, field("rain"), field("permeability"), ice
        )
    )
    a.update(fields, ice=ice, lava=lava, pre_soil=before)
    a["clasts"] = np.maximum(0, a["clasts"] - np.maximum(0, a["z"] - before))
    return {k: value[halo:-halo, halo:-halo].copy() for k, value in a.items()}


def ice_surface(world, u, v, bed, ice, detail):
    from refine import noise

    base = surface(world.data["z"], u / world.h - 0.5, v / world.h - 0.5)
    blend = np.clip(ice / 65, 0, 1)
    z = bed + ice + blend * (base - bed)
    if detail:
        swell = noise(world.seed, world.h, 8, u / 1.4, v / 1.4)
        grain = noise(world.seed, world.h, 11, u / 0.15, v / 0.15)
        strain = noise(world.seed, world.h, 10, u / 1.03, v / 1.03)
        phase = (v + 0.43 * u + 4.2 * swell + 0.61 * strain + 0.11 * grain) / 7.3
        slot = np.exp(-11 * abs(np.sin(np.pi * phase))) * np.clip(
            0.77 + strain * 1.6, 0, 1.35
        )
        slot += np.exp(
            -17 * abs(np.sin(0.48 * u - 0.08 * v + strain + 0.09 * grain))
        ) * np.clip(-strain - 0.15, 0, 1)
        z += blend * (1.3 * swell + 0.09 * grain - slot * (0.85 + 0.61 * swell))
    return z
