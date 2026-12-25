from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
from active_erosion import displacement
from engine import World, DT
from isostasy import Flexure, ROCK


class TestFlexure(unittest.TestCase):
    def test_broad_load_floats_and_narrow_load_is_carried(self):
        f = Flexure((200, 200), 8000)
        broad = np.zeros(f.shape)
        broad[20:180, 20:180] = 10
        self.assertAlmostEqual(f.equilibrium(broad)[100, 100], -10, delta=0.05)
        narrow = np.zeros(f.shape)
        narrow[100, 100] = 10
        w = f.equilibrium(narrow)
        self.assertLess(w[100, 100], 0)
        self.assertGreater(w[100, 100], -0.5)
        self.assertAlmostEqual(w.sum(), -10, delta=0.05)

    def test_neighbour_feels_load_and_opposite_coast_does_not(self):
        f = Flexure((64, 128), 4000)
        load = np.zeros(f.shape)
        load[32, 0] = -100
        w = f.equilibrium(load)
        self.assertGreater(w[32, 5], 0.2 * w[32, 0])
        self.assertLess(abs(w[32, -1]), 1e-3 * w[32, 0])

    def test_grid_independence(self):
        peaks = []
        for h in (2000, 4000, 8000):
            f = Flexure((512000 // h,) * 2, h)
            x = (np.arange(f.shape[0]) + 0.5) * h - 256000
            load = np.exp(-(x**2 + x[:, None] ** 2) / 40000**2) * 100
            peaks.append(f.equilibrium(load).min())
        np.testing.assert_allclose(peaks, peaks[0], rtol=0.02)

    def test_relaxation(self):
        f = Flexure((32, 32), 8000)
        load = np.zeros(f.shape)
        load[8:24, 8:24] = 5
        one = f.change(0.0, load, 2000)
        two = one + f.change(one, load, 2000)
        np.testing.assert_allclose(two, f.change(0.0, load, 4000))
        np.testing.assert_allclose(two, f.equilibrium(load) * (1 - np.exp(-1)))

    def test_parameters(self):
        for opts in (dict(length=0), dict(delay=-1), dict(length=np.nan)):
            with self.assertRaises(ValueError):
                Flexure((8, 8), 4000, **opts)
        with self.assertRaises(ValueError):
            Flexure((8, 8), 4000).equilibrium(np.zeros((8, 9)))


class TestCoupling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.off = World(cells=128, off=["isostasy"])
        cls.on = World(cells=128)
        for w in (cls.off, cls.on):
            for _ in range(4):
                w.step()

    def test_engine_moves_with_load(self):
        self.assertEqual(abs(self.off.isostasy).max(), 0)
        w = self.on
        self.assertGreater(w.isostasy.max(), 1)
        self.assertLess(w.isostasy.min(), 0)
        # Rock motion itself is not a load. Shifting the crust changes nothing.
        before = w.load()
        w.z += 50
        w.uplift += 50
        np.testing.assert_allclose(w.load(), before, atol=1e-9)
        w.z -= 50
        w.uplift -= 50
        # A fold is thickened crust and does weigh on the plate.
        w.folds += 10
        np.testing.assert_allclose(w.load() - before, 10 * ROCK, atol=1e-9)
        w.folds -= 10
        expected = w.flexure.change(w.isostasy, w.load(), DT)
        self.assertGreater(abs(expected).max(), 0)

    def test_eroded_rock_is_partly_restored(self):
        w = self.on
        cut = np.zeros_like(w.z)
        cut[60:130, 60:130] = -100
        w = w.flexure.equilibrium(ROCK * cut)
        self.assertAlmostEqual(w[95, 95], 100 * ROCK, delta=1)

    def test_neighbouring_windows_share_motion(self):
        atlas = self.on.atlas()
        h = int(atlas["spacing"])
        world = SimpleNamespace(h=h)

        def window(cx):
            axis = (np.arange(160) - 79.5) * 80
            x, y = cx + axis[None, :], 500000 + axis[:, None]
            return dict(x=x, y=y, outlet=np.zeros((160, 160), bool))

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "world.npz"
            np.savez(path, uplift=atlas["uplift"], isostasy=atlas["isostasy"])
            for layer in ("uplift", "isostasy"):
                a, b = [
                    displacement(world, window(cx), 0.25, path, layer)
                    for cx in (400000, 406400)
                ]
                np.testing.assert_allclose(a[:, 80:], b[:, :80], atol=1e-9)
                self.assertGreater(np.ptp(a), 0)


if __name__ == "__main__":
    unittest.main()
