import tempfile
import unittest
from pathlib import Path
import numpy as np
from engine import World
from terrain import Terrain
import strata
from scarps import evolve


class Stratigraphy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = World(cells=128)
        for _ in range(3):
            engine.step()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "world.npz"
            np.savez(p, **engine.atlas())
            cls.world = Terrain(p)

    def test_roundtrip(self):
        w = self.world
        y, x = ((np.arange(n) + 0.5) * w.h for n in w.shape)
        a = w.data
        rock, _ = strata.column(w, x, y[:, None])(a["z"] - a["sediment"])
        np.testing.assert_array_equal(rock, a["lithology"])

    def test_tiles(self):
        w = self.world
        x = np.arange(128)[None, :] * 72 + 333000
        y = np.arange(36)[:, None] * 20 + 475000
        z = np.arange(-400, 800, 40)[:, None, None]
        full = strata.column(w, x, y)(z)
        tile = strata.column(w, x[:, 23:], y[5:])(z)
        for a, b in zip(full, tile):
            np.testing.assert_array_equal(a[:, 5:, 23:], b)

    def test_contact_retreat(self):
        z = np.full((24, 24), 100.0)

        def run():
            units = []

            def rock(bed):
                r, unit = strata.volume(
                    42, 0.0, 0.0, bed, 100.0, 0.0, 0.0, 70.0, 30.0, 0.0
                )
                units.append(unit.copy())
                return strata.response(r, 0.5, 0.0, 0.0)

            out = evolve(z, np.full_like(z, 13.0), np.ones_like(z), rock)
            np.testing.assert_allclose(out["delta"] + out["cut"], 0, atol=1e-10)
            self.assertTrue((units[0] == 5).all())
            self.assertTrue((units[-1] != 5).all())
            return out["cut"]

        np.testing.assert_array_equal(run(), run())

    def test_contacts(self):
        z = np.arange(350, -1000, -0.5)
        r, unit = strata.volume(42, 0.0, 0.0, z, 100.0, 0.0, 0.0, 70.0, 0.0, 0.0)
        self.assertEqual(set(unit), set(range(5)))
        self.assertEqual(r[-1], 0)
        rock, u = strata.volume(
            42, 0.0, 0.0, np.array([60.0, 59.99]), 100.0, 0.0, 0.0, 60.0, 30.0, 30.0
        )
        np.testing.assert_array_equal(u, [5, 0])
        self.assertEqual(rock[0], 1)
        with self.assertRaises(ValueError):
            strata.pack(9000, False)
        np.testing.assert_array_equal(
            strata.pack(np.array([2.0, 2.0]), np.array([True, False])), [-8, 8]
        )
