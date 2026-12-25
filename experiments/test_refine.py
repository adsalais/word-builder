"""Conservation, partition invariance and cache tests for terrain generation."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
import numpy as np
from hillslope import gravity
from refine import Regions, draw, digest, subdivide


class Slopes(unittest.TestCase):
    def test_scars_and_deposits(self):
        z = np.full((17, 17), 30.0)
        z[8, 8] = 300
        initial = z.copy()
        q = np.zeros_like(z)
        broken, slide, slow, gain = gravity(z, q, np.ones_like(z), np.ones_like(z), 100)
        self.assertGreater(broken.sum(), 0)
        self.assertLess(z[8, 8], initial[8, 8])
        self.assertGreater(z[8, 9], initial[8, 9])
        self.assertAlmostEqual(q.sum(), broken.sum())
        np.testing.assert_allclose(
            z - initial, gain - slide - slow - broken, atol=1e-10
        )
        self.assertAlmostEqual(z.sum(), initial.sum())

    def test_wet_slide_and_slow_debris(self):
        z = np.indices((7, 12))[1] * 20.0 + 50
        for wet in (0.0, 1.0):
            stock = np.full_like(z, 8.0)
            broken, slide, slow, _ = gravity(
                z.copy(), stock, np.ones_like(z), np.full_like(z, wet), 100, passes=1
            )
            self.assertEqual(broken.sum(), 0)
            self.assertEqual(slide.sum() > 0, bool(wet))
            self.assertGreater(slow.sum(), 0)
            self.assertGreaterEqual(stock.min(), 0)
            self.assertAlmostEqual(stock.sum(), z.size * 8)
        flat = np.ones_like(z)
        self.assertFalse(np.any(gravity(flat, flat.copy(), flat, flat, 100)))


class Regional(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = np.indices((128, 128))
        z = 6500 * np.sin(x * 0.84) + 2300 * np.cos(y * 0.55)
        a = np.ones_like(z)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "fixture.npz"
            np.savez(
                src,
                z=z,
                seed=7,
                spacing=8000,
                sediment=np.where(x % 3 == 0, 0, 20.0),
                q=a * 1e6,
                erodibility=a,
                permeability=a * 0.4,
                aquifer=a * 60,
                river=x == 12,
                lake=x < 0,
                sea=y < 0,
            )
            cls.world = Regions(src)

    def test_grain_split_and_reference(self):
        self.assertEqual(draw(7, "province-x", 0, 0), 2815106234 / 2**32)
        a = np.arange(501)
        np.testing.assert_array_equal(sum(subdivide(a, i) for i in range(4)), a)

    def test_partition(self):
        for d in (1, 2, 4, 6):
            with self.subTest(depth=d):
                center = 64 << d
                w = self.world
                whole = w.window(d, center - 35, center - 40, 83, 81)
                left = w.window(d, center - 35, center - 40, 35, 81)
                right = w.window(d, center, center - 40, 48, 81)
                for k in ("stock", "delta", "rock", "z", "predictor", "change"):
                    np.testing.assert_array_equal(
                        whole[k], np.concatenate([left[k], right[k]], axis=-1)
                    )
                np.testing.assert_array_equal(left["east"], -right["west"])
                if d == 1:
                    self.assertGreater(abs(whole["change"]).max(), 0)

    def test_edges(self):
        node = self.world.tile(1, 0, 0)
        for k in ("east", "west", "south", "north"):
            self.assertFalse(node[k].any())
        with self.assertRaises(ValueError):
            self.world.tile(1, 1, 0)
        with self.assertRaises(ValueError):
            self.world.tile(7, 0, 0)

    def test_cache(self):
        with tempfile.TemporaryDirectory() as cache:
            with ThreadPoolExecutor(2) as pool:
                results = list(
                    pool.map(lambda x: self.world.tile(2, x, 0, cache), [1, 0])
                )
            for x in (0, 1):
                expected = digest(results[1 - x])
                self.assertEqual(expected, digest(self.world.tile(2, x, 0, cache)))
                self.assertEqual(expected, digest(self.world.tile(2, x, 0)))
            p = Path(cache) / self.world.key / "2-0-0.npz"
            with np.load(p) as src:
                bad = dict(src)
            bad["z"][0, 0] += 1
            np.savez(p, **bad)
            with self.assertRaises(ValueError):
                self.world.tile(2, 0, 0, cache)

    def test_sloping_cover_conservation(self):
        from refine import split_stock

        a = np.random.default_rng(42).integers(
            0, 10**16, size=(2, 19, 17), dtype=np.int64
        )
        a[:, 3:6, :3] = 0
        q = split_stock(a, np.arange(34)[None, :], np.arange(38)[:, None])
        self.assertGreaterEqual(q.min(), 0)
        np.testing.assert_array_equal(q.reshape(2, 19, 2, 17, 2).sum((2, 4)), a)
