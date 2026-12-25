"""Coupled offline terrain simulation on a 768 by 1280 km map.

Run python3 engine.py --cells 128 --epochs 25 for a short test.
Run python3 engine.py --off glaciers volcanoes for a paired control.
Run python3 engine.py --land 0.6 for a larger continent.
Run python3 engine.py --size 1024 1024 for a square map.
The output prefix selects both a PNG map and an NPZ array archive.
The same module switches are available to World(seed, cells, off).
"""

from pathlib import Path
import argparse
import numpy as np
from active_probe import prepare, forcing, validate, ocean, SIDE
from atmosphere import climate
from channel_probe import section
from drainage_probe import flow, YEAR
from glacier import Ice
from landscape_probe import CORE, incision, spread, field, blur
from marine import deposit, neighbors
from lake_probe import basins
from offline_probe import route
from processes import eruption, balance_lakes, aquifer, waves, capacity
from folding import Folding
import climate_zones as zones
from hillslope import gravity
from isostasy import Flexure, ROCK, WATER
import materials
import strata
from deposition import Record, SHORE, OFFSHORE, LAKE, LAND

DT = 2000
# East and north extent in km. A tall map gives each climate more room.
MAP = 768, 1280
LAND_SHARE = 0.5  # Default share of the map above the sea, lakes included.
DRIFT = 12.0  # Largest long-term change of sea level per epoch, in metres.
# Each world is played alone, so each one must hold a hot desert.
DESERTS = 0.05  # Target share of the land.
MEMORY = 5  # Epochs averaged in the river sediment record.
MODULES = {
    "tectonics",
    "volcanoes",
    "glaciers",
    "seasons",
    "recycling",
    "lakes",
    "rivers",
    "waves",
    "sea_level",
    "groundwater",
    "folds",
    "gravity",
    "isostasy",
    "latitude",
}


def pool_sediment(lake, capacity, settling):
    """Mix trapped sediment within each pool, preserving its volume and spill height."""
    # The flood-fill path across standing water only selects an outlet.
    # It must not be recorded as a permanent underwater levee.
    room = np.asarray(capacity).reshape(-1)
    for cells in basins(lake):
        if len(cells) < 2:
            continue
        available = room[cells]
        total = available.sum()
        if total > 0:
            settling.flat[cells] = available * (settling.flat[cells].sum() / total)


class World:
    def __init__(self, seed=42, cells=512, off=(), land=LAND_SHARE, latitudes=zones.LATITUDES,
        size=MAP,
    ):
        """cells sets the spacing: 128, 256, 512 mean 8, 4, 2 km."""
        if cells not in (128, 256, 512) or set(off) - MODULES:
            raise ValueError("invalid grid or modules")
        if not 0.2 <= land <= 0.65:
            raise ValueError("land share must be between 0.2 and 0.65")
        if not 0 <= latitudes[0] < latitudes[1] <= 80:
            raise ValueError("latitudes must rise from south to north, 0 to 80")
        if any(v % 256 or not 256 < v <= 1536 for v in size):
            raise ValueError("map sides must be multiples of 256 km, 512 to 1536")
        size = tuple(1000 * int(v) for v in size)
        self.land = land
        self.datum = 0.0
        self.dryness = 0.5
        self.on = MODULES - set(off)
        self.seed = seed
        self.h = SIDE // cells
        src = {}
        self.a = prepare(seed=seed, cells=cells, source=src, land=land, size=size)
        self.x, self.y, g = src["x"], src["y"], src["guide"]
        self.z = self.a.pop("initial")
        # Bend the climate belts so that biomes do not end on ruled lines.
        self.lat = np.clip(
            zones.latitude(self.y, size[1], latitudes)
            + 4.5 * field(seed, 150, self.x, self.y, 210000)
            + 1.8 * field(seed, 151, self.x, self.y, 65000),
            0,
            None,
        )
        # Folds inherited from before the run. Rock layers follow them, but the
        # crust has long since compensated their weight.
        self.old_folds = self.a.pop("old_folds")
        # Broad isostatic root estimate. Thin oceanic crust remains mobile
        # under direct displacement, with little internal continental folding.
        root = np.clip((blur(self.z, 30000 / self.h) + 120) / 1050, 0, 1)
        self.plate = Folding(self.h, g["normal"], self.a["rock"], self.a["mask"] * root)
        self.folds = np.zeros_like(self.z)
        self.flexure = Flexure(self.z.shape, self.h)
        self.isostasy = np.zeros_like(self.z)
        self.initial = self.z.copy()
        self.slope_totals = np.zeros((4, *self.z.shape))
        self.ground = np.zeros_like(self.z)
        self.springs = np.zeros_like(self.z)
        self.exposure = np.zeros_like(self.z)
        validate(self.z, self.h)
        self.k = 0
        self.ice = Ice(self.z.shape, self.h)
        (
            self.stock,
            self.water,
            self.lava,
            self.uplift,
            self.wear,
            self.river_cut,
            self.deposits,
        ) = [np.zeros_like(self.z) for _ in range(7)]
        self.last = np.zeros_like(self.z, dtype=int)
        self.perm = np.clip(
            0.15 + 0.3 * field(seed, 140, self.x, self.y, 48000), 0, 0.8
        )
        # Stable arc sites and one mantle source moving relative to the plate.
        interior = (self.a["mask"] > 0.9) & (self.z > 0)
        arc = interior & g["arc"]
        score = (
            g["score"] + 0.22 * field(seed, 81, self.x, self.y, 19000) + self.z / 2400
        )
        self.vents = []
        for _ in range(20):
            if not arc.any():
                break
            i, j = np.unravel_index(np.where(arc, score, -np.inf).argmax(), arc.shape)
            self.vents.append((self.x[i, j], self.y[i, j]))
            arc &= (self.x - self.x[i, j]) ** 2 + (
                self.y - self.y[i, j]
            ) ** 2 > 52000**2
        inside = interior & (g["interior"] > 10000)
        if not inside.any():
            inside = self.a["mask"] > 0.9
        i, j = np.unravel_index(
            np.where(inside, field(seed, 82, self.x, self.y, 32000), -np.inf).argmax(),
            inside.shape,
        )
        self.hot = np.array([self.x[i, j], self.y[i, j]])
        self.velocity = g["motion"][g["owner"][i, j]]
        self.history = []
        self.level = 0.0
        self.temp = 16.0

        self.local_debris = np.zeros_like(self.z)
        self.sediment_flux = np.zeros_like(self.z)
        self.settling = np.zeros_like(self.z)
        self.record = Record(self.z.shape)
        self.alteration = np.zeros_like(self.z)
        self.background = (self.a["rock"].copy(), self.perm.copy())
        self.materials()

    def materials(self):
        bed = self.z - self.level - self.stock
        cap = strata.pack(self.record.cap, self.record.hot > self.record.cap * 0.5)
        thickness = abs(cap.astype(float)) * 0.25
        rock, _ = strata.volume(
            self.seed,
            self.x,
            self.y,
            bed,
            self.initial + self.uplift - self.level,
            self.initial,
            self.folds + self.old_folds,
            bed - thickness,
            thickness,
            np.where(cap < 0, thickness, 0.0),
            self.level,
            implicit_cap=False,
        )
        rock = np.where(self.record.top >= 0, self.record.top, rock).astype("u1")
        self.alteration[rock != getattr(self, "lithology", rock)] = 0
        self.lithology = rock
        er, k = materials.physical(rock, self.alteration)
        self.a["rock"] = 0.65 * er + 0.35 * self.background[0]
        self.perm = 0.65 * k + 0.35 * self.background[1]

    def load(self):
        """Mass added since the start, in metres of mantle equivalent.

        Folds pile rock on the plate, so their relief weighs on it. Broad
        tectonic uplift counts as already compensated by a deep root, and
        isostatic motion is a response. Both are excluded, as is the changing
        weight of the sea.
        """
        solid = self.z - self.initial - self.uplift + self.folds
        return ROCK * (solid + self.ice.debris) + WATER * self.ice.ice

    def erupt(self):
        sites = [
            (x, y, 155, i)
            for i, (x, y) in enumerate(self.vents)
            if (self.k + 3 * i) % 11 in (1, 2)
        ]
        if self.k % 5 == 1:
            sites.append((*self.hot - self.velocity * (self.k - 1) * 1250, 205, 20))
        if not sites:
            return
        pulse = np.zeros_like(self.z)
        hot_flow = np.zeros_like(pulse)
        for x, y, height, vent in sites:
            near = (abs(self.x - x) < 50000) & (abs(self.y - y) < 50000)
            source = eruption(
                self.x[near], self.y[near], x, y, height, self.seed, vent, self.k
            )
            pulse[near] += source
            if vent == 20:
                hot = np.zeros_like(pulse)
                hot[near] = source
                hot_flow = spread(self.z, hot, 4, self.h) * self.a["mask"]
        lava = spread(self.z, pulse, 4, self.h) * self.a["mask"]
        self.record.eruption(self.k, self.stock, lava, hot_flow > lava * 0.5)
        self.z += lava
        self.lava += lava
        self.alteration *= np.exp(-lava / 2)

    def drainage(self, ice_step):
        z = self.z - self.level
        graph = route(z)
        sea, lake, idx, p, depth = graph
        rain, liquid, evap = climate(
            z,
            sea,
            self.water,
            self.h,
            self.temp,
            "seasons" in self.on,
            "recycling" in self.on,
            self.lat if "latitude" in self.on else None,
            self.dryness,
        )
        if ice_step and "latitude" in self.on:
            hot = zones.hot_desert(z, rain.mean(0), self.lat)[CORE][~sea[CORE]]
            step = np.clip(2 * (DESERTS - hot.mean()), -0.08, 0.08)
            self.dryness = float(np.clip(self.dryness + step, 0, 1))
        dry = ~(sea | lake)
        if ice_step and "glaciers" in self.on:
            self.ice.temp = self.temp
            if "latitude" in self.on:
                # Warm summers melt more than the annual mean suggests.
                self.ice.temp = (
                    self.temp
                    + 0.45 * zones.swing(self.lat)
                    - zones.relief_cooling(z, self.lat)
                    # The ice cap makes its own cold.
                    - 14 * np.clip((self.lat - zones.CAP) / 1.5, 0, 1)
                )
            runoff = np.zeros_like(z)
            # Four representative 50-year ice windows per epoch. Convert
            # their net storage change to the full epoch's annual flux.
            for _ in range(4):
                # Limit firn retention, route the remainder as liquid.
                retained = np.minimum(liquid, np.maximum(0, 650 - self.ice.ice) / 50)
                out, lift, cut, release = self.ice.step(
                    self.k, 50, z, dry, retained, self.stock, np.inf
                )
                if hasattr(self, "retained"):
                    self.retained = np.minimum(self.retained, self.stock - lift)
                self.stock += release - lift
                self.z += release - lift - cut
                runoff += (out - retained) * 50 / DT
                z = self.z - self.level
            liquid += runoff
            z = self.z - self.level
            graph = route(z)
            sea, lake, idx, p, depth = graph
        # Release previous storage into the new drainage graph even if a
        # depression disappeared. Transit through flooded cells pays seepage
        # before filling available storage and spilling downstream.
        liquid = liquid + np.maximum(0, self.water / DT - evap)
        if ice_step:
            if "groundwater" in self.on:
                liquid, self.springs = aquifer(
                    z, sea, liquid, self.perm, self.ground, DT
                )
            self.input_runoff = liquid.copy()
        elif hasattr(self, "input_runoff"):
            # Re-route exact inputs of the completed epoch on its final bed.
            liquid = self.input_runoff
        stored = np.zeros_like(z)
        room = depth.ravel() * self.h**2 / DT
        leak = self.perm.ravel() * self.h**2

        if "groundwater" in self.on:
            if ice_step:
                self.infiltration = np.minimum(
                    self.perm, np.maximum(0, capacity(self.perm) - self.ground) / DT
                )
            if hasattr(self, "infiltration"):
                leak = self.infiltration.ravel() * self.h**2
        recharge = np.zeros_like(z)
        # Open water loses what the air can take beyond the local rain.
        thirst = np.zeros_like(z)
        if "latitude" in self.on:
            warmth = zones.at_ground(self.temp, z, self.lat)
            open_water = 1.3 * zones.evaporation(rain.mean(0), warmth)[0]
            thirst = np.maximum(0, open_water - rain.mean(0)) * self.h**2
        thirst = thirst.ravel()
        self.lake_loss = np.zeros_like(z)

        def retain(i, q):
            dried = min(q, thirst[i])
            self.lake_loss.flat[i] = dried / self.h**2
            # The sum can exceed the inflow by a rounding error.
            return min(q, dried + soak(i, q - dried))

        def soak(i, q):
            seep = min(q, leak[i])
            recharge.flat[i] = seep * DT / self.h**2
            held = min(q - seep, room[i])
            stored.flat[i] = held * DT / self.h**2
            return min(q, seep + held)

        data, s, f, _ = flow(
            z,
            4,
            -1,
            self.h,
            routing=graph,
            runoff=liquid,
            retain=retain if "lakes" in self.on else None,
        )
        if "lakes" in self.on:
            balance_lakes(z, lake, stored)
            if ice_step and "groundwater" in self.on:
                self.ground += recharge
                assert np.all(self.ground <= capacity(self.perm) + 1e-8)
        return data, s, f, stored, rain

    def landscape(self, data, s, f):
        sea, lake, idx, p, depth, area, q = data
        z = self.z - self.level
        exposure = waves(z, sea, self.h) if "waves" in self.on else np.zeros_like(z)
        self.exposure = exposure
        shore = neighbors(sea.astype(float)) > 0
        wear = (
            shore * (~sea) * exposure * self.a["rock"] * 7
            if "waves" in self.on
            else np.zeros_like(z)
        )
        wear = np.minimum(wear, np.maximum(0, z + 0.2))
        eroded = np.zeros_like(z)
        if "rivers" in self.on:
            # 0.4 m/y reference runoff. The actual annual flux sets incision.
            coeff = (
                0.19 * (500 / self.h) * np.sqrt(q / 400000) * self.a["rock"] * (~lake)
            )
            eroded = incision(z, 0, idx, p, s, f, coeff, limit=60)
            # Overtopping spillways wear down even on flat outlet cells.
            exits = p[idx[lake.ravel()[idx]]]
            exits = exits[~(sea | lake).ravel()[exits]]
            eroded.flat[exits] += np.minimum(
                np.minimum(z.flat[exits], 25), q.flat[exits] / 4e6
            )
        self.river_cut += eroded
        self.wear += wear
        self.stock = np.maximum(0, self.stock - eroded - wear)
        self.retained = np.minimum(getattr(self, "retained", self.stock), self.stock)
        self.z -= eroded + wear
        load = eroded.ravel().tolist()
        settling = np.zeros_like(z)
        dy, dx = np.gradient(self.z, self.h)
        cap = (
            np.where(lake, np.minimum(14, depth), 8 * np.exp(-np.hypot(dx, dy) / 0.012))
            .ravel()
            .tolist()
        )
        passed = [0.0] * z.size
        primary, second, weight = [v.tolist() for v in (p, s, f)]
        for i in idx.tolist():
            here = min(cap[i], load[i])
            settling.flat[i] = here
            left = load[i] - here
            passed[i] = left
            load[primary[i]] += left * (1 - weight[i])
            if weight[i]:
                load[second[i]] += left * weight[i]
        # Solid volume leaving each cell by river, in m3/year. Local windows
        # read it where a river enters them.
        flux = np.array(passed).reshape(z.shape) * self.h**2 / DT
        self.sediment_flux += (flux - self.sediment_flux) / min(max(self.k, 1), MEMORY)
        # Perfect mixing of upstream load and debris eroded in this cell.
        # This tracer never changes the routed volume or the export ledger.
        total_load = np.asarray(load).reshape(z.shape)
        self.local_debris += (
            settling
            * np.divide(
                eroded, total_load, out=np.zeros_like(eroded), where=total_load > 0
            )
            * (~lake)
        )
        pool_sediment(lake, cap, settling)
        self.stock += settling
        self.z += settling
        marine = np.array(load).reshape(z.shape) * sea
        rock = self.z - self.level - self.stock
        protected = sea & ((self.a["mask"] == 0) | (q > 50 * YEAR))
        beach, _, export = deposit(
            rock,
            self.stock,
            sea,
            protected,
            marine,
            np.zeros_like(z),
            wear,
            exposure if "waves" in self.on else np.zeros_like(z),
            12,
            DT,
        )
        self.retained = np.minimum(self.retained, self.stock - beach)
        self.z = rock + self.stock + self.level
        self.deposits += settling + beach
        # Thickness settling in each cell, in metres per year.
        rate = (settling + beach) / DT
        self.settling += (rate - self.settling) / min(max(self.k, 1), MEMORY)
        return export

    def drift(self):
        """Move the interglacial sea level slowly to hold the target land share."""

        def error(shift):
            sea = ocean(self.z - self.datum - shift)[CORE]
            return (~sea).mean() - self.land

        # The share jumps when the sea breaches a low plain, so test connected
        # flooding. The error decreases with the shift. Keep the best trial.
        best = {0.0: error(0.0)}
        low, high = (0.0, DRIFT) if best[0.0] > 0 else (-DRIFT, 0.0)
        end = high if best[0.0] > 0 else low
        best[end] = error(end)
        if best[0.0] * best[end] < 0:
            for _ in range(4):
                middle = (low + high) / 2
                best[middle] = error(middle)
                low, high = (middle, high) if best[middle] > 0 else (low, middle)
        self.datum += min(best, key=lambda v: (abs(best[v]), abs(v)))

    def step(self):
        before = (
            self.z.sum() + self.ice.debris.sum() - self.lava.sum() - self.uplift.sum()
        )
        self.k += 1
        phase = (self.k - 1) % 50 + 1
        cold = np.sin(np.pi * phase / 25) ** 2
        self.temp = 17 - 12 * cold
        if "latitude" in self.on:
            self.temp = zones.sea_level(self.lat, cold)
        self.level = 0.0
        if "sea_level" in self.on:
            self.drift()
            self.level = self.datum - 75 * cold
        if "tectonics" in self.on:
            dz = forcing(self.a, phase, mechanical=True)
            before_plastic = self.plate.plastic.copy()
            if "folds" in self.on:
                change = self.plate.advance(dz, self.z)
                self.folds += change
                dz += change
            self.record.motion.advance(dz, self.plate.plastic - before_plastic, self.h)
            self.uplift += dz
            self.last[dz >= 10] = self.k
            self.z += dz
        if "isostasy" in self.on:
            # Respond to the masses moved up to the end of the previous epoch.
            dz = self.flexure.change(self.isostasy, self.load(), DT)
            self.record.motion.advance(dz, np.zeros_like(dz), self.h)
            self.isostasy += dz
            self.uplift += dz
            self.z += dz
        if "volcanoes" in self.on:
            self.erupt()
        self.materials()
        self.retained = self.stock.copy()
        old_bed = self.z - self.stock
        data, s, f, self.water, rain = self.drainage(True)
        export = self.landscape(data, s, f)
        if "gravity" in self.on:
            wet = np.clip(self.ground / capacity(self.perm) + 0.25 * rain.mean(0), 0, 1)
            pre_slide = self.stock.copy()
            moved = np.stack(
                gravity(self.z, self.stock, self.a["rock"], wet, self.h, self.level)
            )
            self.slope_totals += moved
            self.retained = np.minimum(self.retained, pre_slide - moved[1] - moved[2])
        # Newly exposed rock loses the weathering memory of the removed layer.
        wet = rain.mean(0)
        exposed = (self.z > self.level) * np.exp(-self.stock / 2 - self.ice.ice / 5)
        frost = np.exp(-(((self.temp - 0.006 * self.z) / 5) ** 2))
        yield_rate = (
            materials.LUT["chemical"][self.lithology]
            + frost * materials.LUT["frost"][self.lithology]
        )
        self.alteration += (
            (1 - self.alteration) * exposed * 0.035 * wet / (1 + wet) * yield_rate
        )
        self.alteration *= np.exp(-np.maximum(0, old_bed - self.z + self.stock) / 3)
        sea, lake = data[:2]
        depth = np.maximum(0, self.level - self.z)
        shore = (depth < 20) | (self.exposure * np.exp(-depth / 12) > 0.08)
        lake = lake & (self.water > 1.5)
        source = np.where(
            sea, np.where(shore, SHORE, OFFSHORE), np.where(lake, LAKE, LAND)
        )
        self.record.finish(
            self.k,
            self.stock,
            np.maximum(0, self.retained),
            old_bed - self.z + self.stock,
            source,
        )
        self.materials()
        validate(self.z - self.level, self.h)
        after = (
            self.z.sum() + self.ice.debris.sum() - self.lava.sum() - self.uplift.sum()
        )
        assert abs(after + export - before) < 1e-4 and self.stock.min() >= -1e-8
        self.history.append(
            [
                self.k * DT,
                self.level,
                self.z[CORE].max(),
                self.ice.ice.max(),
                self.lava.sum(),
                self.water.sum(),
                data[-1].max() / YEAR,
                export,
            ]
        )
        return self.history[-1]

    def atlas(self):
        (sea, lake, idx, p, depth, area, q), _, _, stored, rain = self.drainage(False)
        z = self.z - self.level
        pool = lake & (stored > 1.5)
        # A full lake can be too shallow to draw near its inlets and outlet.
        # Carry the river across it at the common water level.
        brim = lake & ~pool & (stored >= depth - 1e-6)
        river = (~(sea | lake) | brim) & (q > YEAR)
        cells = np.flatnonzero(river)
        width = np.zeros_like(z)
        channel = np.zeros_like(z)
        slope = np.clip((z.flat[cells] - z.flat[p[cells]]) / self.h, 0.0003, 0.08)
        _, channel.flat[cells], width.flat[cells], _ = section(
            q.flat[cells] / YEAR, slope
        )
        ground = zones.at_ground(self.temp, z, self.lat)
        slope_y, slope_x = np.gradient(z, self.h)
        # Hollows whose lake evaporates. Desert rivers may end there.
        dry_bed = lake & ~pool
        salt = np.zeros_like(lake)
        for hollow in basins(lake):
            bed = z.flat[hollow]
            # Salt gathers on the bottom only, not on the flanks of the basin.
            low = bed < bed.min() + 3 + 0.05 * np.ptp(bed)
            salt.flat[hollow] = low
        salt &= dry_bed
        stage = np.clip(self.ground / capacity(self.perm), 0, 1)
        biome = zones.classify(
            z,
            sea,
            pool,
            self.ice.ice,
            ground,
            rain,
            self.lat,
            np.hypot(slope_x, slope_y),
            stage,
            salt,
            np.where(river, q / YEAR, 0),
            0.28 * field(self.seed, 152, self.x, self.y, 38000)
            + 0.16 * field(self.seed, 153, self.x, self.y, 13000),
        )
        layers = dict(
            biome=biome,
            dry_bed=dry_bed,
            temperature=np.broadcast_to(ground, z.shape),
            latitude=self.lat,
            z=z,
            initial=self.initial,
            lithology=self.lithology,
            volcanic_cap=strata.pack(
                self.record.cap, self.record.hot > self.record.cap * 0.5
            ),
            alteration=np.rint(self.alteration * 255).astype("u1"),
            cover_type=materials.surface(
                self.lithology,
                self.stock,
                lake,
                sea,
                river,
                self.ice.wear,
                self.slope_totals[3],
                self.lava,
                self.deposits,
                self.local_debris,
            ),
            folds=self.folds + self.old_folds,
            rockfall=self.slope_totals[0],
            landslide=self.slope_totals[1],
            creep=self.slope_totals[2],
            colluvium=self.slope_totals[3],
            erodibility=self.a["rock"],
            permeability=self.perm,
            aquifer=self.ground,
            baseflow=self.springs,
            exposure=self.exposure,
            sea=sea,
            lake=pool,
            water=stored,
            sediment=self.stock,
            lava=self.lava,
            ice=self.ice.ice,
            ice_peak=self.ice.peak,
            glacial_cut=self.ice.wear,
            river_cut=self.river_cut,
            wave_cut=self.wear,
            deposit=self.deposits,
            uplift=self.uplift,
            isostasy=self.isostasy,
            last=self.last * DT,
            rain=rain.mean(0),
            q=q,
            sediment_flux=self.sediment_flux,
            settling=self.settling,
            river=river,
            width=width,
            channel_depth=channel,
            area=area,
            step=np.where(sea, 0, (p - np.arange(z.size)).reshape(z.shape)),
        )
        return {k: v[CORE] for k, v in layers.items()} | dict(
            seasons=rain[:, 32:-32, 32:-32],
            oases=zones.oases(
                biome[CORE], z[CORE], stage[CORE], river[CORE], self.seed, self.h
            ),
            history=np.array(self.history),
            **self.record.export(CORE),
            material_version=materials.VERSION,
            strata_version=strata.VERSION,
            spacing=self.h,
            seed=self.seed,
            level=self.level,
            modules=sorted(self.on),
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cells", type=int, choices=(128, 256, 512), default=512,
        help="grid spacing: 128, 256 or 512 for 8, 4 or 2 km",
    )
    parser.add_argument(
        "--size", type=int, nargs=2, default=MAP, metavar=("EAST", "NORTH"),
        help="map extent in km, multiples of 256",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument(
        "--land", type=float, default=LAND_SHARE, help="target land share, 0.2 to 0.65"
    )
    parser.add_argument(
        "--latitudes",
        type=float,
        nargs=2,
        default=zones.LATITUDES,
        metavar=("SOUTH", "NORTH"),
        help="degrees at the bottom and top of the map",
    )
    parser.add_argument("--off", choices=sorted(MODULES), nargs="+", default=[])
    parser.add_argument("--out", type=Path, default=Path("world"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if not 0.2 <= args.land <= 0.65:
        parser.error("land must be between 0.2 and 0.65")
    world = World(args.seed, args.cells, args.off, args.land, args.latitudes, args.size)
    print(
        "year sea_level_m peak_m ice_max_m lava_sum_m water_sum_m max_flow_m3_s export_sum_m"
    )
    for _ in range(args.epochs):
        print(*("%g" % v for v in world.step()), flush=True)
    atlas = world.atlas()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_suffix(".npz"), **atlas)
    from engine_view import render

    render(atlas, args.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
