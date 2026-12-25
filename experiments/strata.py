"""Implicit rock volume in metres. Z is relative to atlas sea level."""

import numpy as np
import deposition
from materials import LUT, structure
from refine import draw, interpolate

VERSION = 1


def pack(thickness, hot):
    """Signed quarter metres. Positive denotes arc, negative hot spot."""
    q = np.rint(thickness * 4)
    if np.any((q > 32767) | (q < 0) | ~np.isfinite(q)):
        raise ValueError("volcanic thickness outside atlas range")
    return np.where(hot, -q, q).astype(np.int16)


def load(src, a):
    z = a["z"]

    def get(k):
        return src[k] if k in src else np.zeros_like(z)

    level = float(src["level"]) if "level" in src else 0.0
    init = src["initial"] if "initial" in src else z + level
    datum = init + get("uplift") - level
    bed = z - a["sediment"]
    if "strata_version" in src:
        if int(src["strata_version"]) != VERSION:
            raise ValueError("unknown stratigraphy")
        cap = src["volcanic_cap"]
        if cap.dtype != np.int16 or cap.shape != z.shape:
            raise ValueError("invalid volcanic cap")
    else:
        cap = pack(
            np.minimum(get("lava"), np.maximum(0, bed - datum)), a["lithology"] == 1
        )
    deposition.load(src, a)
    thickness = abs(cap.astype(float)) * 0.25
    a.update(
        sea_datum=np.asarray(level),
        datum=datum,
        paleo=init,
        cap_depth=thickness,
        hot_depth=np.where(cap < 0, thickness, 0.0),
        cap_base=bed - thickness,
    )


def volume(
    seed, x, y, z, datum, paleo, folds, base, depth, hot, level=0.0, implicit_cap=True
):
    # PERF (Rust) Cache the horizontal terms per active column during repeated cuts.
    t = draw(seed, "dip", 0, 0) * np.pi
    u = x * np.cos(t) + y * np.sin(t)
    v = y * np.cos(t) - x * np.sin(t)
    # Oblique fault shares the fracture field's phase. Local throw bounded at 39 m.
    fault = np.floor((u + 0.42 * v + 185 * np.sin(v / 513) + 0.73 * (z + level)) / 1820)
    wave = np.sin(u / 820 + 1.4 * np.sin(v / 1650))
    basin = np.clip((900 - paleo) / 1100, 0, 1)
    roof = (
        datum
        - 0.28 * folds
        + 85 * wave
        + 39 * np.sin(1.7 * fault)
        + 46 * np.sin((u - v) / 2860)
    )
    # Each positive thickness is measured down from the preceding contact.
    d = roof - z
    a = 45 + 24 * np.sin(v / 1270) + 35 * basin
    b = a + 87 + 45 * np.sin((u + v) / 1950) + 35 * basin
    c = b + 48 + 28 * np.sin(u / 730)
    bottom = c + 100 + 65 * basin + 45 * np.sin(v / 870)
    basement = np.where(paleo < -500, 1, np.where(abs(folds) > 220, 8, 0))
    top = np.where(paleo < 230, 3, np.where(paleo < 460, 4, 5))
    rock = np.select(
        [d < a, d < b, d < c, d < bottom],
        [top, np.where(abs(folds) > 175, 6, 7), 3, 5],
        default=basement,
    )
    unit = np.select([d < a, d < b, d < c, d < bottom], [0, 1, 2, 3], default=4)
    # Inclined feeder cutting older horizons near volcanic centres.
    # Sample a warped family of feeder sheets. Their strike, dip and
    # aperture vary along the volcanic belt, independently of tile bounds.
    dip = 0.24 * np.sin(u / 1930) + 0.16 * np.cos(v / 1510)
    cross = v + 310 * np.sin(u / 1150) + 200 * np.cos(v / 1030) + dip * (z - base)
    width = 13 + 6 * np.sin((u + v) / 396)
    dyke = (
        (depth > 35)
        & (z > base - 1100)
        & (np.cos((u - v) / 1120) > -0.52)
        & (abs(630 * np.sin(cross / 630)) < width)
    )
    cap = implicit_cap & (depth > 0) & (z >= base)
    volcanic = np.where(hot > depth * 0.5, 1, 2)
    rock = np.where(
        cap, np.where(depth < 12, 9, volcanic), np.where(dyke, volcanic, rock)
    )
    return rock.astype("u1"), np.where(cap, 5, np.where(dyke, 6, unit)).astype("u1")


def column(world, x, y):
    # Inputs broadcast, e.g. a line of xy locations and a vertical column of z.
    bx, by = x / world.h - 0.5, y / world.h - 0.5

    def at(k):
        return interpolate(world.data[k], bx, by)

    args = tuple(
        at(k) for k in ("datum", "paleo", "folds", "cap_base", "cap_depth", "hot_depth")
    )
    historical = "bed_offsets" in world.data
    if historical:
        events = deposition.local_events(world.data, bx, by)
        roof = at("z") - at("sediment")

    def query(z):
        rock, unit = volume(
            world.seed,
            x,
            y,
            z,
            *args,
            world.data["sea_datum"],
            implicit_cap=not historical,
        )
        if historical:
            return deposition.overlay(events, roof, z, rock, unit, interpolate)
        return rock, unit

    return query


def response(rock, hard, joint, alteration):
    return structure(
        hard, joint, LUT["strength"][rock] * (1 - 0.36 * alteration), LUT["joint"][rock]
    )


def provenance(world, x, y, z):
    """Return deposition epoch and environment. (0,-1) means no recorded bed."""
    bx, by = x / world.h - 0.5, y / world.h - 0.5
    a = world.data
    shape = np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z))
    epoch = np.zeros(shape, dtype="u4")
    source = np.full(shape, -1, dtype="i1")
    if "bed_offsets" not in a:
        return epoch, source
    events = deposition.local_events(a, bx, by)
    roof = interpolate(a["z"], bx, by) - interpolate(a["sediment"], bx, by)
    return deposition.overlay(
        events, roof, z, epoch, source, interpolate, provenance=True
    )
