"""Climate by latitude and the biomes it supports.

A compressed planet for a game map: the southern edge lies at the equator and
the northern edge below the polar circle. Latitudes in degrees, temperatures in
Celsius, water depths in metres per year. Artistic presets, not a climate model.
"""

from typing import NamedTuple
import numpy as np

LATITUDES = 0.0, 72.0
CAP = 67.5  # Land north of this stays under ice, about the last 80 km.
LAPSE = 0.0065
# Peaks here stand about half as high as real ones. Air in the tropics cools
# faster above HIGH, so that their summits can keep snow, as Kilimanjaro did.
HIGH = 1500.0
TROPICAL_LAPSE = 0.014
SHIFT = 8.0  # Degrees by which the rain belts follow the sun.


class Biome(NamedTuple):
    name: str
    label: str
    rgb: tuple


# Append only. The index is stored in the atlas.
BIOMES = (
    Biome("ocean", "Océan", (19, 59, 86)),
    Biome("lake", "Lac", (59, 164, 203)),
    Biome("ice", "Glace", (238, 246, 250)),
    Biome("tundra", "Toundra", (158, 165, 140)),
    Biome("taiga", "Taïga", (62, 96, 84)),
    Biome("temperate_forest", "Forêt tempérée", (88, 138, 72)),
    Biome("temperate_rainforest", "Forêt pluviale tempérée", (44, 112, 84)),
    Biome("steppe", "Steppe", (184, 178, 108)),
    Biome("cold_desert", "Désert froid", (190, 172, 148)),
    Biome("mediterranean", "Méditerranéen", (150, 150, 78)),
    Biome("hot_desert", "Désert chaud", (232, 200, 134)),
    Biome("savanna", "Savane", (206, 178, 84)),
    Biome("tropical_dry_forest", "Forêt tropicale sèche", (124, 158, 62)),
    Biome("rainforest", "Forêt équatoriale", (26, 104, 48)),
    Biome("alpine", "Alpin", (142, 132, 128)),
    Biome("wetland", "Marais", (86, 124, 104)),
    Biome("mangrove", "Mangrove", (40, 128, 104)),
    Biome("salt_flat", "Désert de sel", (240, 232, 220)),
    Biome("fertile_valley", "Vallée fertile", (96, 150, 60)),
    Biome("sea_ice", "Banquise", (206, 224, 234)),
)
ID = {b.name: i for i, b in enumerate(BIOMES)}
RGB = np.array([b.rgb for b in BIOMES], dtype=float)


def latitude(y, side, span=LATITUDES):
    return span[0] + (span[1] - span[0]) * np.clip(y / side, 0, 1)


def sea_level(lat, cold=0.0):
    """Annual mean at sea level. cold is 1 at the peak of a glaciation."""
    return 27.0 - 0.0058 * lat**2 - cold * (3.0 + 7.0 * np.clip(lat / 60, 0, 1))


def relief_cooling(z, lat):
    """Extra cooling of tropical heights, on top of the ordinary lapse rate."""
    tropical = np.clip((44 - lat) / 14, 0, 1)
    return TROPICAL_LAPSE * tropical * np.maximum(0, z - HIGH)


def at_ground(sea_temp, z, lat):
    return sea_temp - LAPSE * np.maximum(0, z) - relief_cooling(z, lat)


def swing(lat):
    """Half the difference between the summer and winter means."""
    return 1.0 + 0.15 * lat


def bump(lat, centre, width):
    return np.exp(-(((lat - centre) / width) ** 2))


def belts(lat):
    """Readiness of the air to rain. Rising at the equator, sinking near 25."""
    return np.clip(
        0.75 + 2.1 * bump(lat, 0, 11) - 0.92 * bump(lat, 26, 10) + 0.45 * bump(lat, 52, 13),
        0.04,
        None,
    )


def winds(lat):
    """Shares of air moving east, north, west and south, in sweep order."""
    # Trade winds blow west, mid-latitude winds blow east.
    west = 1 / (1 + np.exp((lat - 29) / 3.5))
    east = 1 - west
    side = 0.16
    return np.stack(
        [
            side + (1 - 4 * side) * east,
            side * np.ones_like(lat),
            side + (1 - 4 * side) * west,
            side * np.ones_like(lat),
        ]
    )


def evaporation(rain, temp):
    """Annual loss by plants and soil, near total where the air is hot and dry."""
    potential = 0.055 * np.maximum(0, temp + 5)
    loss = rain * -np.expm1(-potential / np.maximum(rain, 1e-6))
    return potential, loss


DESERT = 0.24  # Rain over evaporation below which a land is a desert.


def hot_desert(z, rain, lat):
    """Where a hot desert lies outside of a glaciation."""
    temp = at_ground(sea_level(lat), z, lat)
    potential, _ = evaporation(rain, temp)
    return (temp > 17) & (rain < DESERT * np.maximum(potential, 0.05))


def classify(z, sea, lake, ice, temp, rain, lat, slope, stage, salt, q, blend=0.0):
    """Biome index of each cell.

    temp is the annual mean at the ground. rain holds the summer and winter
    halves as annual rates. stage is the share of the aquifer that is full.
    salt marks the bottoms of evaporated lakes. q is the river flow in m3/s.
    blend is a small noise that interlaces neighbouring biomes at their border.
    """
    summer, winter = rain[0], rain[-1]
    total = (summer + winter) / 2
    warm, cold = temp + swing(lat), temp - swing(lat)
    potential, _ = evaporation(total, temp)
    wet = total / np.maximum(potential, 0.05) * np.exp(blend)
    warm = warm + 3 * blend
    dry_summer = summer < 0.62 * winter
    out = np.full(z.shape, ID["temperate_forest"], np.uint8)

    def put(where, name):
        out[where] = ID[name]

    put(total > 1.35, "temperate_rainforest")
    put(wet < 0.62, "steppe")
    put(wet < DESERT, "cold_desert")
    put(dry_summer & (cold > 2) & (wet > DESERT) & (wet < 1.3), "mediterranean")
    hot = cold > 15
    warmish = temp > 17
    put(warmish & (wet < DESERT), "hot_desert")
    put(hot & (wet >= DESERT), "savanna")
    put(hot & (wet >= 0.62), "tropical_dry_forest")
    put(hot & (wet >= 0.95) & (np.minimum(summer, winter) > 0.7), "rainforest")
    # Cold limits follow the warmest season, as the tree line does.
    put((temp < 5) & (wet >= 0.3), "taiga")
    put(warm < 11.5, "tundra")
    put((warm < 11.5) & (temp + LAPSE * np.maximum(z, 0) + relief_cooling(z, lat) > 4), "alpine")
    flat = (slope < 0.004) & (z < 250)
    put(flat & (stage > 0.8) & (wet > 0.75) & (warm > 9), "wetland")
    dry = wet < 0.4
    put(salt & dry & (temp > 4), "salt_flat")
    # A river from wetter mountains keeps a green strip through dry country.
    strip = q > 4
    wide = np.pad(q > 40, 1)
    n, m = z.shape
    strip = strip | (
        np.any(
            [wide[i : i + n, j : j + m] for i, j in ((0, 1), (2, 1), (1, 0), (1, 2))],
            axis=0,
        )
        & (slope < 0.02)
    )
    put(strip & dry & (warm > 12) & ~salt, "fertile_valley")
    near = np.pad(sea, 1, mode="edge")
    n, m = z.shape
    shore = np.any(
        [near[i : i + n, j : j + m] for i in range(3) for j in range(3)], axis=0
    )
    put(shore & (z < 12) & (cold > 17) & (wet > 0.3), "mangrove")
    put(ice > 20, "ice")
    put(warm < 0, "ice")
    put((lat < 40) & (temp < 0.5), "ice")
    put(lake, "lake")
    put(sea, "ocean")
    put(sea & (temp + 3 * blend < -1.2), "sea_ice")
    return out


def oases(biome, z, ground, river, seed, h, spacing=70000.0):
    """Rare desert springs, as rows of east, north (m) and pond radius (m).

    The atlas only picks places. Ponds are far smaller than its cells, so the
    local terrain shapes them. Springs favour low ground with a full aquifer.
    """
    desert = (biome == ID["hot_desert"]) | (biome == ID["cold_desert"])
    n, m = z.shape
    near = np.pad(z, 2, mode="edge")
    around = np.mean(
        [near[i : i + n, j : j + m] for i in range(5) for j in range(5)], axis=0
    )
    rng = np.random.default_rng([seed, 160])
    score = np.clip((around - z) / 25, -1, 2) + ground + 0.6 * rng.random(z.shape)
    score = np.where(desert & ~river, score, -np.inf)
    y, x = (np.indices(z.shape) + 0.5) * h
    out = []
    while len(out) < 40 and np.isfinite(score.max()):
        i, j = np.unravel_index(score.argmax(), z.shape)
        dx, dy = rng.uniform(-0.3, 0.3, 2) * h
        out.append((x[i, j] + dx, y[i, j] + dy, rng.uniform(140, 420)))
        gap = spacing * rng.uniform(0.7, 1.6)
        score[(x - x[i, j]) ** 2 + (y - y[i, j]) ** 2 < gap**2] = -np.inf
    return np.array(out).reshape(-1, 3)
