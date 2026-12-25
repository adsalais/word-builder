"""Stable atlas IDs and artistic end-members. Unitless except repose (degrees)."""

from typing import NamedTuple
import numpy as np

VERSION = 1


class Profile(NamedTuple):
    name: str
    strength: float
    permeability: float
    joint: float
    frost: float
    chemical: float
    fines: float
    repose: float
    rgb: str
    roughness: float


# Append only. Change VERSION when changing the persisted interpretation.
#                 strength, K, joints, frost, dissolution, fine yield, angle, RGB, roughness
PROFILES = (
    Profile("Granite", 0.90, 0.09, 0.67, 0.67, 0.32, 0.28, 39, "b6a49a", 0.64),
    Profile("Basalte", 0.86, 0.18, 1.12, 0.54, 0.42, 0.26, 41, "58545a", 0.70),
    Profile("Andésite", 0.76, 0.14, 0.95, 0.73, 0.47, 0.35, 39, "827776", 0.73),
    Profile("Calcaire", 0.57, 0.48, 1.05, 0.68, 1.0, 0.62, 35, "cec3a7", 0.54),
    Profile("Dolomie", 0.72, 0.29, 0.88, 0.55, 0.68, 0.44, 38, "b4aa97", 0.63),
    Profile("Grès", 0.48, 0.61, 0.86, 0.81, 0.41, 0.70, 33, "c28f69", 0.81),
    Profile("Schiste", 0.44, 0.15, 1.30, 0.98, 0.50, 0.61, 36, "827e71", 0.69),
    Profile("Ardoise", 0.68, 0.06, 1.38, 0.89, 0.28, 0.45, 37, "65707b", 0.45),
    Profile("Gneiss", 0.84, 0.12, 0.91, 0.60, 0.28, 0.32, 40, "9c9693", 0.60),
    Profile("Tuf", 0.32, 0.56, 1.19, 0.95, 0.69, 0.79, 32, "ac9180", 0.86),
    Profile(
        "Argiles et limons", 0.09, 0.04, 0.12, 0.52, 0.33, 0.94, 24, "96765f", 0.51
    ),
    Profile("Alluvions", 0.16, 0.52, 0.19, 0.41, 0.34, 0.58, 31, "b6a077", 0.78),
    Profile("Moraine", 0.26, 0.34, 0.35, 0.76, 0.37, 0.31, 36, "938c80", 0.87),
    Profile("Éboulis", 0.25, 0.72, 0.44, 0.67, 0.24, 0.17, 41, "998877", 0.88),
    Profile("Cendres", 0.10, 0.39, 0.14, 0.71, 0.64, 0.91, 29, "746963", 0.85),
    Profile("Régolithe", 0.19, 0.28, 0.22, 0.52, 0.45, 0.54, 33, "a38c72", 0.81),
    Profile("Argilite", 0.33, 0.035, 1.14, 0.86, 0.54, 0.88, 29, "70675f", 0.74),
)
ROCK_COUNT = 10
LUT = {
    name: np.array([getattr(p, name) for p in PROFILES])
    for name in Profile._fields
    if name not in ("name", "rgb")
}
RGB = np.array([list(bytes.fromhex(p.rgb)) for p in PROFILES], dtype=np.uint8)


def substrate(initial, folds, uplift, lava, hot):
    # Proxy for the exposed unit, not a reconstruction of burial pressure.
    rock = np.select(
        [initial < -500, initial < 160, initial < 340, initial < 800],
        [1, 3, 4, 5],
        default=0,
    )
    deformation = abs(folds) + 0.22 * np.maximum(0, uplift)
    rock = np.select(
        [deformation > 640, deformation > 220, deformation > 105],
        [8, 6, 7],
        default=rock,
    )
    return np.select(
        [lava > 35, lava > 5], [np.where(hot > lava * 0.5, 1, 2), 9], default=rock
    ).astype("u1")


def surface(
    rock, stock, lake, sea, river, glacial, colluvium, lava, deposited, local=0.0
):
    deposit = np.select(
        [
            lake | sea,
            river,
            glacial > 25,
            colluvium > np.maximum(local, deposited - local),
            (lava > 5) & (lava <= 35),
            local > deposited - local,
        ],
        [10, 11, 12, 13, 14, 15],
        default=11,
    )
    return np.where(stock >= 0.05, deposit, rock).astype("u1")


def physical(rock, alteration):
    strength = LUT["strength"][rock] * (1 - 0.36 * alteration)
    perm = LUT["permeability"][rock]
    return np.clip(1.7 - 1.5 * strength, 0.2, 1.7), np.clip(
        perm + 0.13 * alteration, 0, 0.8
    )


def attach(src, a):
    z = a["z"]
    if "material_version" in src:
        if int(src["material_version"]) != VERSION:
            raise ValueError("unsupported material version")
        rock, cover, weather = (
            src[k] for k in ("lithology", "cover_type", "alteration")
        )
        if np.any((rock >= 10) & (rock != 16)):
            raise ValueError("invalid substrate")
        for data, n in ((rock, len(PROFILES)), (cover, len(PROFILES)), (weather, 256)):
            if data.shape != z.shape or data.dtype != np.uint8 or int(data.max()) >= n:
                raise ValueError("invalid material field")
        alteration = weather / 255.0
    else:

        def get(k):
            return src[k] if k in src else 0.0

        lava = get("lava")
        rock = substrate(
            src["initial"] if "initial" in src else z,
            get("folds"),
            get("uplift"),
            lava,
            0.0,
        )
        cover = surface(
            rock,
            a["sediment"],
            a["lake"],
            a["sea"],
            a["river"],
            get("glacial_cut"),
            get("colluvium"),
            lava,
            get("deposit"),
            np.minimum(get("deposit"), get("river_cut")),
        )
        alteration = np.zeros_like(z)
        er, k = physical(rock, alteration)
        a["erodibility"] = 0.65 * er + 0.35 * a["erodibility"]
        a["permeability"] = 0.65 * k + 0.35 * a["permeability"]
    a.update(lithology=rock, cover_type=cover, alteration=alteration)
    # PERF (Rust) Decode profiles once per active tile, not per vertex.
    fraction = -np.expm1(-a["sediment"] / 0.4)
    for name in (
        "strength",
        "joint",
        "frost",
        "chemical",
        "fines",
        "repose",
        "roughness",
    ):
        a["mat_" + name] = LUT[name][rock]
    a["mat_strength"] *= 1 - 0.36 * alteration
    a["cover_fines"] = a["mat_fines"] + fraction * (
        np.where(
            cover == 15,
            0.75 * a["mat_fines"] + 0.25 * LUT["fines"][15],
            LUT["fines"][cover],
        )
        - a["mat_fines"]
    )
    a["talus_limit"] = np.tan(
        np.deg2rad(
            a["mat_repose"] + fraction * (LUT["repose"][cover] - a["mat_repose"])
        )
    )


def structure(hard, joint, strength, intensity):
    return 0.57 * hard + 0.43 * strength, np.minimum(1, joint * intensity)
