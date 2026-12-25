"""Integration and process controls. Run with python3 -m unittest test_engine."""

from copy import deepcopy
import unittest
import numpy as np
from engine import World, MODULES, DT, YEAR
from atmosphere import climate
from drainage_probe import flow


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = World(cells=128)

    def test_repeat_and_controls(self):
        a, b, c = [deepcopy(self.base) for _ in range(3)]
        c.on.clear()
        for w in (a, b, c):
            for _ in range(3):
                w.step()
        for key in ("z", "water", "lava", "stock", "input_runoff"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        np.testing.assert_array_equal(c.z, c.initial)
        for key in ("water", "lava", "wear", "uplift", "river_cut", "stock"):
            self.assertEqual(getattr(c, key).max(), 0)
        self.assertEqual(c.level, 0)
        self.assertEqual(c.atlas()["seasons"].shape[0], 1)
        self.assertEqual(a.on, MODULES)
        self.assertGreater(a.lava.sum(), 0)
        self.assertGreater(a.wear.sum(), 0)
        self.assertGreater(a.river_cut.sum(), 0)
        self.assertGreater(a.water.sum(), 0)
        self.assertGreater(a.stock.sum(), 0)

    def test_cold_and_warm(self):
        a = deepcopy(self.base)
        for _ in range(25):
            a.step()
        self.assertGreater(a.ice.wear.max(), 0)
        self.assertLess(a.ice.peak.max(), 1000)
        self.assertGreater(a.ice.peak.max(), a.ice.ice.max())
        self.assertGreater(a.uplift.max(), 0)
        self.assertTrue(np.isclose(a.ice.ledger[0], a.ice.ledger[1:].sum()))
        z = a.z.copy()
        atlas = a.atlas()
        np.testing.assert_array_equal(a.z, z)
        self.assertEqual(atlas["history"][-1, 0], 25 * DT)
        # 16 km of open ocean, two cells on this grid.
        self.assertTrue(atlas["sea"][:2].all() and atlas["sea"][-2:].all())
        self.assertTrue(atlas["sea"][:, :2].all() and atlas["sea"][:, -2:].all())
        self.assertGreater(atlas["channel_depth"].max(), 0)
        self.assertGreater(atlas["width"].max(), 0)
        self.assertTrue(np.all(atlas["q"] >= 0))
        self.assertGreater(atlas["q"].max() / YEAR, 1)

    def test_recycling_and_winds(self):
        z = np.zeros((80, 80))
        z[5:-5, 5:-5] = 300
        sea = z == 0
        args = (z, sea, np.zeros_like(z), 8000, 15)
        rain, *_ = climate(*args)
        dry, *_ = climate(*args, recycle=False)
        self.assertGreater(rain[:, 30:50, 30:50].mean(), dry[:, 30:50, 30:50].mean())
        self.assertFalse(np.array_equal(*rain))

    def test_rain_drives_cut(self):
        a = deepcopy(self.base)
        b = deepcopy(a)
        a.on = b.on = {"rivers"}
        for w, r in ((a, 0.0), (b, 0.4)):
            data, s, f, _ = flow(w.z, 4, -1, w.h, runoff=np.full_like(w.z, r))
            w.landscape(data, s, f)
        self.assertEqual(a.river_cut.max(), 0)
        self.assertGreater(b.river_cut.max(), 0)

    def test_independent_switches(self):
        for name, attribute in [
            ("volcanoes", "lava"),
            ("rivers", "river_cut"),
            ("waves", "wear"),
            ("lakes", "water"),
        ]:
            with self.subTest(disabled=name):
                a = deepcopy(self.base)
                a.on.remove(name)
                a.step()
                self.assertEqual(getattr(a, attribute).max(), 0)
                self.assertGreater(a.stock.sum(), 0)
        a = deepcopy(self.base)
        a.on -= {"glaciers", "tectonics", "sea_level"}
        a.k = 11
        a.step()
        self.assertEqual(a.ice.peak.sum() + a.uplift.sum(), 0)
        self.assertEqual(a.level, 0)
        self.assertGreater(a.river_cut.sum(), 0)

    def test_lake_budget(self):
        a = deepcopy(self.base)
        a.step()
        (sea, lake, _, _, depth, _, q), _, _, stored, _ = a.drainage(False)
        self.assertTrue(np.all(stored <= depth + 1e-8))
        total = a.input_runoff.sum() * a.h**2
        held = stored.sum() * a.h**2 / DT
        seep = total - held - q[sea].sum() - a.lake_loss.sum() * a.h**2
        self.assertGreater(seep, 0)
        self.assertLessEqual(seep, a.perm[lake].sum() * a.h**2 + 1e-5)
        a.on.remove("lakes")
        data, *_ = a.drainage(False)
        self.assertAlmostEqual(data[-1][sea].sum() / total, 1)


class Continent(unittest.TestCase):
    def test_land_share_is_configurable(self):
        for target in (0.35, 0.6):
            with self.subTest(land=target):
                w = World(cells=128, land=target)
                for _ in range(50):
                    w.step()
                self.assertAlmostEqual((~w.atlas()["sea"]).mean(), target, delta=0.1)
        with self.assertRaises(ValueError):
            World(cells=128, land=0.9)

    def test_old_folds_shape_uplands_only(self):
        w = World(cells=256)
        old = w.old_folds
        high = (w.initial > 900) & (w.initial < 1300)
        self.assertGreater(old[high].std(), 40)
        low = (w.initial > 0) & (w.initial < 250)
        self.assertLess(old[low].std(), 0.4 * old[high].std())
        self.assertEqual(abs(w.folds).max(), 0)

    def test_ocean_needs_a_deep_strait(self):
        from active_probe import ocean

        z = np.full((40, 40), 100.0)
        z[:3], z[-3:], z[:, :3], z[:, -3:] = [-500.0] * 4
        z[15:25, 15:25] = -500.0
        self.assertFalse(ocean(z)[20, 20])
        z[20, 25:37] = -100.0
        self.assertTrue(ocean(z)[20, 20])
        self.assertFalse(ocean(z, 200.0)[20, 20])
        self.assertTrue(ocean(z, 50.0)[20, 20])
        self.assertTrue(ocean(z, 200.0)[1, 1])

    def test_atlas_loads_with_sediment(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from terrain import Terrain
        from long_erosion import inputs

        w = World(cells=128)
        for _ in range(12):
            w.step()
        a = w.atlas()
        flux = a["sediment_flux"]
        self.assertGreater(a["settling"][a["sea"]].max(), 0)
        self.assertGreater(a["settling"][a["river"]].mean(), 0)
        self.assertTrue(np.all(flux >= 0))
        self.assertGreater(flux[a["river"]].mean(), 0)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "w.npz"
            np.savez(path, **a)
            t = Terrain(path)
        q = np.where(a["river"], a["q"], 0)
        q[:4] = q[-4:] = q[:, :4] = q[:, -4:] = 0
        # Any one of these may start below a lake, where the load is trapped.
        loads = []
        for k in np.argsort(-q.ravel())[:5]:
            i, j = np.unravel_index(k, q.shape)
            window = inputs(t, (j + 0.5) * w.h, (i + 0.5) * w.h, 64, 80)
            loads.append(window["entry_load"].max(initial=0))
        self.assertGreater(max(loads), 0)


class SedimentMixing(unittest.TestCase):
    def test_submerged_paths_do_not_leave_ridges(self):
        from engine import pool_sediment

        cap = np.zeros((12, 12))
        cap[1:6, 1:6] = 14
        cap[8:10, 3:6] = [[2, 4, 6], [8, 10, 12]]
        cap[8, 9] = 3
        lake = cap > 0
        results = []
        for diagonal in (False, True):
            deposits = np.zeros_like(cap)
            if diagonal:
                np.fill_diagonal(deposits[1:6, 1:6], 14)
            else:
                deposits[3, 1:6] = 14
            deposits[9, 4] = 7
            deposits[8, 9] = 2
            deposits[0, 0] = 1
            pool_sediment(lake, cap, deposits)
            np.testing.assert_allclose(deposits[1:6, 1:6], 70 / 25)
            self.assertAlmostEqual(deposits[8:10, 3:6].sum(), 7)
            self.assertTrue(np.all(deposits[lake] <= cap[lake]))
            self.assertEqual(deposits[8, 9], 2)
            self.assertEqual(deposits[0, 0], 1)
            results.append(deposits)
        np.testing.assert_array_equal(*results)


class Latitude(unittest.TestCase):
    def test_belts_and_seasons(self):
        import climate_zones as zones

        y, x = np.mgrid[0:128, 0:128] * 8000.0
        lat = zones.latitude(y, 1024000)
        z = np.full(lat.shape, 150.0)
        z[:8], z[-8:], z[:, :8], z[:, -8:] = [-200.0] * 4
        sea = z < 0
        rain, liquid, _ = climate(
            z, sea, np.zeros_like(z), 8000, zones.sea_level(lat), lat=lat
        )

        def band(a, low, high):
            return a[(lat >= low) & (lat < high) & ~sea].mean()

        total = rain.mean(0)
        self.assertGreater(band(total, 3, 8), 3 * band(total, 22, 32))
        # Westerly winds water the west coast, trade winds leave it dry.
        west = np.where(x < 160000, total, np.nan)
        inside = (x < 160000) & ~sea
        self.assertGreater(
            west[inside & (lat > 44) & (lat < 56)].mean(),
            1.2 * west[inside & (lat > 22) & (lat < 32)].mean(),
        )
        self.assertGreater(band(rain[0], 14, 20), 1.3 * band(rain[1], 14, 20))
        self.assertGreater(band(rain[1], 32, 38), 1.3 * band(rain[0], 32, 38))
        self.assertGreaterEqual(liquid.min(), 0)
        biome = zones.classify(
            z,
            sea,
            z > 1e9,
            np.zeros_like(z),
            zones.sea_level(lat) - zones.LAPSE * np.maximum(z, 0),
            rain,
            lat,
            np.full_like(z, 0.02),
            np.zeros_like(z),
            z > 1e9,
            np.zeros_like(z),
        )
        found = {zones.BIOMES[k].name for k in np.unique(biome)}
        self.assertLessEqual(
            {"rainforest", "savanna", "hot_desert", "mediterranean", "taiga"}, found
        )
        self.assertGreaterEqual(len(found), 9)

    def test_tropical_peaks_keep_snow(self):
        import climate_zones as zones

        def ground(z, lat):
            return zones.at_ground(zones.sea_level(lat), z, lat)

        self.assertLess(ground(2500, 5), 0)
        self.assertGreater(ground(1500, 5), 5)
        self.assertGreater(ground(200, 5), 20)
        # Ranges outside the tropics keep the ordinary lapse rate.
        self.assertAlmostEqual(ground(2000, 50), zones.sea_level(50) - 13)

    def test_map_shapes(self):
        tall = World(cells=128)
        self.assertEqual(tall.z[32:-32, 32:-32].shape, (160, 96))
        self.assertAlmostEqual(tall.y[-33, 40], 1280000 - 4000)
        tall.step()
        square = World(cells=128, size=(1024, 1024))
        self.assertEqual(square.z[32:-32, 32:-32].shape, (128, 128))
        with self.assertRaises(ValueError):
            World(cells=128, size=(700, 1280))

    def test_every_world_holds_a_desert(self):
        for seed in (42, 137):
            with self.subTest(seed=seed):
                w = World(seed, 128)
                for _ in range(10):
                    w.step()
                a = w.atlas()
                import climate_zones as zones

                # Epoch 10 lies in a glaciation. Judge the rain by warm times.
                hot = zones.hot_desert(a["z"], a["rain"], a["latitude"])
                self.assertGreater(hot[~a["sea"]].mean(), 0.01)

    def test_slanted_winds_leave_no_straight_edge(self):
        from atmosphere import sweep

        # A square island. Its rain shadow must not follow the grid rows.
        z = np.full((80, 80), -50.0)
        z[30:50, 20:75] = 100
        z[30:50, 20:26] = 2500
        dry = np.zeros_like(z)

        def edge(slants):
            rain = np.mean([sweep(z, z < 0, dry, 8000, 0, slant=s) for s in slants], 0)
            self.assertGreaterEqual(rain.min(), 0)
            jump = abs(np.diff(rain[25:55, 30:70], axis=0))
            # A ruled edge jumps on the same row in every column.
            return jump.mean(1).max()

        self.assertLess(edge((-1, 1)), 0.7 * edge((0,)))

    def test_oases_are_rare_and_in_deserts(self):
        import climate_zones as zones

        biome = np.full((128, 128), zones.ID["savanna"], np.uint8)
        biome[40:90, 20:110] = zones.ID["hot_desert"]
        z = np.random.default_rng(1).normal(300, 10, biome.shape)
        dry = np.zeros(biome.shape, bool)
        spots = zones.oases(biome, z, np.zeros_like(z), dry, 42, 8000)
        self.assertGreater(len(spots), 3)
        self.assertLess(len(spots), 41)
        i, j = (spots[:, 1] // 8000).astype(int), (spots[:, 0] // 8000).astype(int)
        self.assertTrue((biome[i, j] == zones.ID["hot_desert"]).all())
        biome[:] = zones.ID["taiga"]
        self.assertEqual(len(zones.oases(biome, z, z * 0, dry, 42, 8000)), 0)

    def test_moisture_mixes_without_loss(self):
        from atmosphere import sweep

        z = np.full((60, 60), 100.0)
        z[:30, :5] = -10
        sea = z < 0
        plain = sweep(z, sea, np.zeros_like(z), 8000, 0)
        mixed = sweep(z, sea, np.zeros_like(z), 8000, 0, mix=4)
        self.assertEqual(plain[31:].max(), 0)
        self.assertGreater(mixed[31:].max(), 0)

    def test_switch_restores_uniform_climate(self):
        w = World(cells=128, off=["latitude"])
        w.step()
        self.assertEqual(np.ndim(w.temp), 0)
        with self.assertRaises(ValueError):
            World(cells=128, latitudes=(40, 10))


class Landmasses(unittest.TestCase):
    def test_number_varies_by_seed(self):
        from continent_probe import landmasses

        counts = np.bincount([landmasses(s) for s in range(300)], minlength=4)
        self.assertEqual(counts[0], 0)
        self.assertGreater(counts[1:].min(), 50)
        self.assertEqual(landmasses(42), landmasses(42))

    def test_plates_leave_ocean_between_masses(self):
        from offline_probe import continents

        size = np.array([768000.0, 1280000.0])
        for seed in range(8):
            p = np.random.default_rng(seed).uniform(0, size, (30, 2))
            for masses in (1, 2, 3):
                land = continents(seed, p, size, masses)
                self.assertTrue(land.any() and not land.all())


class LandscapeProcesses(unittest.TestCase):
    def test_partial_lake(self):
        from processes import balance_lakes
        from engine_view import lake_alpha

        bed = np.full((7, 7), 20.0)
        bed[2, 2:5] = [0, 2, 9]
        water = np.zeros_like(bed)
        water[2, 2] = 10
        balance_lakes(bed, bed < 20, water)
        np.testing.assert_array_equal(water[2, 2:5], [6, 4, 0])
        self.assertEqual(water.sum(), 10)
        mask = np.asarray(lake_alpha(bed, water, 70))
        self.assertGreater(mask[45, 25], 230)
        self.assertEqual(mask[25, 25], 0)
        self.assertLess(mask[45, 45], 10)

    def test_volcanic_volume_and_asymmetry(self):
        from processes import eruption

        x, y = np.meshgrid(*[np.arange(-50000, 50001, 2000)] * 2)
        cone = 155 * np.maximum(0, 1 - np.hypot(x, y) / 15000)
        lava = eruption(x, y, 0, 0, 155, 42, 3, 6)
        self.assertAlmostEqual(lava.sum(), cone.sum())
        self.assertFalse(np.allclose(lava, lava[::-1]))
        self.assertFalse(np.allclose(lava, eruption(x, y, 0, 0, 155, 42, 3, 7)))
        self.assertGreaterEqual(lava.min(), 0)

    def test_groundwater_return_and_budget(self):
        from processes import aquifer

        z = np.full((7, 7), 200.0)
        z[3, 3] = 0
        rain = np.ones_like(z) * 0.35
        perm = np.full_like(z, 0.5)
        stock = np.zeros_like(z)
        q, springs = aquifer(z, z < 0, rain, perm, stock, DT)
        self.assertAlmostEqual(q.sum() * DT + stock.sum(), rain.sum() * DT)
        self.assertGreater(springs[3, 3], springs[0, 0])
        before = stock.sum()
        q, _ = aquifer(z, z < 0, rain * 0, perm, stock, DT)
        self.assertGreater(q.sum(), 0)
        self.assertAlmostEqual(q.sum() * DT + stock.sum(), before)

    def test_coastal_shelter(self):
        from processes import waves

        z = np.full((81, 81), -45.0)
        z[:, 55:] = 5
        exposed = waves(z, z < 0, 2000)
        z[:, 50] = 10
        sheltered = waves(z, z < 0, 2000)
        self.assertGreater(exposed[40, 55], sheltered[40, 55] * 2)
        self.assertEqual(exposed[40, 56], 0)
        self.assertLessEqual(exposed.max(), 1)

    def test_compression_controls_fold_direction(self):
        from folding import Folding

        y, x = np.indices((96, 96))
        z = 1000 + 12 * np.cos(x * np.pi / 12) + 12 * np.cos(y * np.pi / 12)

        def run(axis, pressure):
            normal = np.zeros((*z.shape, 2))
            normal[..., axis] = 1.0
            plate = Folding(2000, normal, np.ones_like(z), np.ones_like(z))
            load = np.full_like(z, pressure)
            for _ in range(12):
                plate.advance(load, z + plate.w)
            return plate.w

        np.testing.assert_array_equal(run(0, 0), 0)
        a, b = run(0, 3), run(1, 3)
        np.testing.assert_allclose(a, b.T, atol=1e-8)
        self.assertGreater(np.std(np.diff(a, axis=1)), 4 * np.std(np.diff(a, axis=0)))
        self.assertGreater(np.ptp(a), 5)

    def test_no_inherited_fold_template(self):
        a = World(cells=128)
        b = World(cells=128, off=["folds"])
        np.testing.assert_array_equal(a.initial, b.initial)
        for w in (a, b):
            for _ in range(3):
                w.step()
        self.assertGreater(np.max(np.abs(a.folds)), 0)
        self.assertEqual(np.max(np.abs(b.folds)), 0)

    def test_combined_water_budget(self):
        from processes import capacity
        from offline_probe import route

        world = World(cells=128, off=["glaciers"])
        for _ in range(3):
            z = world.z - world.level
            ocean = route(z)[0]
            _, rain, evap = climate(
                z, ocean, world.water, world.h, world.temp,
                lat=world.lat, dryness=world.dryness
            )
            before = (
                world.ground.sum() + world.water.sum() + DT * (rain.sum() - evap.sum())
            )
            data, _, _, world.water, _ = world.drainage(True)
            sea, _, _, _, _, _, q = data
            after = (
                world.ground.sum()
                + world.water.sum()
                + world.lake_loss.sum() * DT
                + q[sea].sum() * DT / world.h**2
            )
            self.assertTrue(np.all(world.ground <= capacity(world.perm) + 1e-8))
            self.assertTrue(np.isclose(before, after, rtol=1e-11))

    def test_folds_stay_bounded(self):
        from folding import Folding, THICKENING

        y, x = np.indices((96, 96))
        z = 1000 + 120 * np.cos(x * np.pi / 9)
        normal = np.zeros((*z.shape, 2))
        normal[..., 0] = 1.0
        plate = Folding(2000, normal, np.ones_like(z), np.ones_like(z))
        for _ in range(400):
            plate.advance(np.full_like(z, 8.0), z + plate.w + plate.plastic)
        self.assertGreater(plate.plastic.max(), 0.5 * THICKENING)
        self.assertLessEqual(plate.plastic.max(), THICKENING)
        self.assertLess((plate.w + plate.plastic).max(), THICKENING + 1580)

    def test_plastic_retention(self):
        from folding import Folding

        y, x = np.indices((96, 96))
        z = 1000 + 120 * np.cos(x * np.pi / 9)
        normal = np.zeros((*z.shape, 2))
        normal[..., 0] = 1.0
        plate = Folding(2000, normal, np.ones_like(z), np.ones_like(z))
        displacement = np.zeros_like(z)
        for i in range(75):
            load = np.full_like(z, 12.0 if i < 25 else 0.0)
            displacement += plate.advance(load, z + displacement)
            np.testing.assert_allclose(plate.w + plate.plastic, displacement, atol=1e-8)
            if i == 24:
                locked = plate.plastic.copy()
        self.assertGreater(locked.max(), 0)
        self.assertTrue(np.all(plate.plastic >= locked))
        self.assertLess(np.abs(plate.w).max(), locked.max())
