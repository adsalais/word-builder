"""Neighbouring windows, river connections and grid independence."""

import unittest
import numpy as np
import test_long_erosion as fixture
from active_probe import forcing
from engine import World
from long_erosion import (
    around,
    CYCLE_YEARS,
    Column,
    evolve,
    evolve_tiles,
    inputs,
    merge,
    neighbourhood,
)


class Exchange(unittest.TestCase):
    def setUp(self):
        f = fixture.LongTest()
        f.setUp()
        self.w = f.w
        self.tiles = neighbourhood(self.w, 1600, 1600, 2, 2, 17, 80)
        self.whole = inputs(self.w, 1600, 1600, 32, 80)

    def solve(self, cycles):
        return evolve_tiles(
            {
                k: (a, Column(self.w, a, cycles, "deformed"), None)
                for k, a in self.tiles.items()
            },
            cycles,
            [cycles],
        )

    def merge(self, results, key="z"):
        out = np.zeros((32, 32))
        for (i, j), d in results.items():
            y, x = i * 15, j * 15
            out[y : y + 17, x : x + 17][1:-1, 1:-1] = d[key][1:-1, 1:-1]
        return out[1:-1, 1:-1]

    def test_tiles_cover_the_same_ground(self):
        joined = self.merge(self.tiles)
        np.testing.assert_allclose(joined, self.whole["z"][1:-1, 1:-1], atol=1e-9)

    def test_shared_borders_and_budget(self):
        r = self.solve(12)
        west, east = r[0, 0], r[0, 1]
        np.testing.assert_array_equal(west["z"][1:-1, -1], east["z"][1:-1, 1])
        np.testing.assert_array_equal(west["z"][1:-1, -2], east["z"][1:-1, 0])
        # The slope descends west, so the western window must be fed.
        self.assertGreater(west["supply"].sum(), 0)
        area = 80 * 80
        lost = sum((d["export"] - d["supply"]).sum() for d in r.values())
        start = self.merge(self.tiles)
        self.assertAlmostEqual((start - self.merge(r)).sum() * area / lost, 1)

    def test_joined_windows_match_one_large_window(self):
        cycles = 12
        whole = evolve(
            self.whole, Column(self.w, self.whole, cycles, "deformed"), cycles
        )
        joint = self.solve(cycles)
        for key in ("z", "removed", "fine", "gravel"):
            np.testing.assert_allclose(
                self.merge(joint, key), whole[key][1:-1, 1:-1], atol=1e-7
            )
        alone = {
            k: evolve(a, Column(self.w, a, cycles, "deformed"), cycles)
            for k, a in self.tiles.items()
        }
        error = abs(self.merge(alone) - whole["z"][1:-1, 1:-1])
        self.assertGreater(error.max(), 1)

    def test_upstream_river_cuts(self):
        a = self.whole
        dry = evolve(a, Column(self.w, a, 10, "deformed"), 10)
        a["river"] = np.zeros_like(a["z"])
        a["river"][16] = 50000.0
        wet = evolve(a, Column(self.w, a, 10, "deformed"), 10)
        gain = wet["removed"] - dry["removed"]
        self.assertGreater(gain[16, 2:-2].mean(), 1)
        self.assertGreater(gain[16, 2:-2].mean(), 5 * abs(gain[5, 2:-2]).mean())


    def test_river_sediment_enters_within_its_budget(self):
        a = self.whole
        a["river"] = np.zeros_like(a["z"])
        a["river"][16] = 50000.0
        # The slope descends west, so the river comes in from the east.
        cycles = 12
        dry = evolve(a, Column(self.w, a, cycles, "deformed"), cycles)
        a["entry"] = np.array([[16, 30, 16, 31]])
        a["entry_load"] = np.array([1000.0])
        wet = evolve(a, Column(self.w, a, cycles, "deformed"), cycles)
        self.assertEqual(dry["upstream"], 0)
        self.assertGreater(wet["upstream"], 0)
        self.assertLessEqual(wet["upstream"], wet["carried"])
        self.assertAlmostEqual(wet["upstream"], wet["supply"].sum(), places=5)
        # The bed is held at the entrance, never raised above its start.
        self.assertGreater(wet["z"][16, 30], dry["z"][16, 30])
        self.assertLessEqual(wet["z"][16, 30], a["z"][16, 30] + 1e-9)

    def test_joined_windows_ignore_internal_crossings(self):
        cycles = 8
        for a in [self.whole, *self.tiles.values()]:
            a["river"] = np.zeros_like(a["z"])
        # Whole-grid row 9, crossing the outer rim and then the shared border.
        self.whole["entry"] = np.array([[9, 30, 9, 31]])
        self.whole["entry_load"] = np.array([1000.0])
        self.tiles[0, 1]["entry"] = np.array([[9, 15, 9, 16]])
        self.tiles[0, 1]["entry_load"] = np.array([1000.0])
        self.tiles[0, 0]["entry"] = np.array([[9, 15, 9, 16]])
        self.tiles[0, 0]["entry_load"] = np.array([1000.0])
        whole = evolve(
            self.whole, Column(self.w, self.whole, cycles, "deformed"), cycles
        )
        joint = self.solve(cycles)
        self.assertEqual(joint[0, 0]["upstream"], 0)
        self.assertAlmostEqual(joint[0, 1]["upstream"], whole["upstream"], places=3)
        np.testing.assert_allclose(self.merge(joint), whole["z"][1:-1, 1:-1], atol=1e-7)


class Shores(unittest.TestCase):
    def world(self):
        f = fixture.LongTest()
        f.setUp()
        w, a = f.w, f.w.data
        n, m = a["z"].shape
        a["z"] = np.full((n, m), 50.0)
        for k in ("lake", "sea", "river"):
            a[k] = np.zeros((n, m), bool)
        a["water"] = np.zeros((n, m))
        a["step"] = np.zeros((n, m), int)
        return w, a, w.h

    def test_flat_shore_is_not_a_cell_edge(self):
        w, a, h = self.world()
        # Shallow water beyond these cells is missing from the atlas.
        a["lake"][2:4, 2:4] = True
        a["water"][2:4, 2:4] = 5
        d = inputs(w, 3 * h, 3 * h, 60, 4 * h / 60)
        wet = d["outlet"]
        self.assertGreater(wet.sum(), 100)
        edge = np.array([row.argmax() for row in wet if row.any()])
        self.assertGreater(len(np.unique(edge)), 5)
        self.assertTrue((d["z"][~wet] > 40).all())

    def test_joined_lakes_stay_joined(self):
        w, a, h = self.world()
        stride = a["z"].shape[1] + 64
        # Two lake cells touch by a corner, or have a dry cell between them.
        a["lake"][2, 2] = a["lake"][3, 3] = True
        a["water"][a["lake"]] = 5
        a["step"][2, 2] = stride + 1
        d = inputs(w, 3 * h, 3 * h, 60, 4 * h / 60)
        # Flood from one lake through wet neighbours, up to the other.
        reach = np.zeros_like(d["outlet"])
        reach[15, 15] = True
        for _ in range(reach.size):
            grown = around(reach).max(0) & d["outlet"]
            if (grown == reach).all():
                break
            reach = grown
        self.assertTrue(reach[44, 44])


class Channels(unittest.TestCase):
    def test_river_keeps_its_bed(self):
        f = fixture.LongTest()
        f.setUp()
        a = inputs(f.w, 1600, 1600, 32, 80)
        x, y = np.broadcast_arrays(a["x"], a["y"])
        # A straight river falling west between two rough hillsides.
        a["z"] = 20 + 0.004 * x + 0.12 * abs(y - 1640)
        a["cover"] = np.full_like(a["z"], 3.0)
        a["grade"] = np.where(abs(y - 1640) < 1, a["z"] - 2.5, np.inf)
        a["river"] = np.where(abs(y - 1640) < 1, 50000.0, 0.0)
        out = evolve(a, Column(f.w, a, 60, "deformed"), 60)
        row = np.flatnonzero(np.isfinite(a["grade"][:, 5]))[0]
        inside = slice(2, -2)
        np.testing.assert_allclose(
            out["z"][row, inside], a["grade"][row, inside], atol=0.5
        )
        self.assertTrue(out["channel"][row, inside].all())
        self.assertGreater(
            (out["z"][row + 2, inside] - out["z"][row, inside]).min(), 1
        )


class Floods(unittest.TestCase):
    """A gentle plain falling west into shallow water, crossed by one river."""

    def setUp(self):
        f = fixture.LongTest()
        f.setUp()
        self.w = f.w
        self.whole = inputs(self.w, 1600, 1600, 32, 80)
        self.tiles = neighbourhood(self.w, 1600, 1600, 2, 2, 17, 80)
        for a in [self.whole, *self.tiles.values()]:
            x, y = np.broadcast_arrays(a["x"], a["y"])
            a["z"] = 0.0015 * (x - 1000)
            a["outlet"] = a["z"] < 0
            a["stand"] = np.zeros_like(a["z"])
            a["cover"] = np.zeros_like(a["z"])
            a["settling"] = np.full_like(a["z"], 0.01)
            a["river"] = np.zeros_like(a["z"])
            a["flood"] = np.where(abs(y - 1640) < 1, 3.0, 0.0)

    def run_whole(self, cycles):
        a = self.whole
        return evolve(a, Column(self.w, a, cycles, "deformed"), cycles)

    def test_plain_and_delta_grow_within_the_atlas_rate(self):
        a, cycles = self.whole, 30
        out = self.run_whole(cycles)
        rise = out["z"] - a["z"]
        near = (a["flood"] > 0) & ~a["outlet"]
        self.assertGreater(rise[1:-1, 1:-1][near[1:-1, 1:-1]].mean(), 0.5)
        self.assertGreater((out["land"] & a["outlet"]).sum(), 0)
        self.assertGreater(out["spread"], 0)
        budget = a["settling"].sum() * CYCLE_YEARS * cycles * a["r"] ** 2
        self.assertLessEqual(out["spread"], budget)
        # New land stands just above the water it filled.
        new = out["land"] & a["outlet"]
        self.assertLess(out["z"][new].max(), 3.6)
        a["flood"] = np.zeros_like(a["z"])
        self.assertEqual(self.run_whole(cycles)["spread"], 0)

    def test_joined_windows_flood_as_one(self):
        cycles = 20
        whole = self.run_whole(cycles)
        joint = evolve_tiles(
            {
                k: (a, Column(self.w, a, cycles, "deformed"), None)
                for k, a in self.tiles.items()
            },
            cycles,
        )
        for key in ("z", "land", "fine"):
            np.testing.assert_allclose(
                merge(joint, key), whole[key][1:-1, 1:-1].astype(float), atol=1e-7
            )
        self.assertAlmostEqual(
            sum(d["spread"] for d in joint.values()) / whole["spread"], 1
        )


class Grid(unittest.TestCase):
    def test_same_continent_and_uplift(self):
        worlds = [World(cells=n) for n in (128, 256)]
        a, b = [w.initial[32:-32, 32:-32] for w in worlds]
        b = b.reshape(160, 2, 96, 2).mean((1, 3))
        self.assertLess(abs(a - b).mean(), 25)
        self.assertLess(abs((a > 0).mean() - (b > 0).mean()), 0.01)
        volume = [
            sum(forcing(w.a, k, mechanical=True).sum() for k in (5, 20, 40)) * w.h**2
            for w in worlds
        ]
        self.assertAlmostEqual(volume[0] / volume[1], 1, delta=0.03)


class Rivers(unittest.TestCase):
    def test_no_gaps(self):
        w = World(cells=128)
        for _ in range(12):
            w.step()
        a = w.atlas()
        n = a["z"].shape[1]
        i, j = np.where(a["river"])
        step = a["step"][i, j]
        dy = np.rint(step / (n + 64)).astype(int)
        y, x = i + dy, j + step - dy * (n + 64)
        joined = (a["river"] | a["lake"] | a["sea"])[y, x]
        # Only a river drying out in a closed basin may end on land.
        fades = a["dry_bed"][y, x] | (a["q"][y, x] < a["q"][i, j])
        self.assertTrue(np.all(fades[~joined]))
        self.assertLess((~joined).mean(), 0.03)
        stage = a["z"] + a["water"]
        self.assertTrue(
            np.all(np.where(a["sea"], 0, stage)[y, x] <= stage[i, j] + 1e-6)
        )


if __name__ == "__main__":
    unittest.main()
