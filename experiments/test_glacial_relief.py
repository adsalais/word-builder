import unittest
from collections import Counter
import numpy as np
from glacial_relief import surface, bedforms
from types import SimpleNamespace
from fractures import buttresses
from scarps import lowpass


class GlacialRelief(unittest.TestCase):
    def test_nodes_limits_and_overlaps(self):
        a = np.random.default_rng(42).integers(0, 200, (7, 9)).astype(float)
        np.testing.assert_array_equal(surface(a, np.arange(9), np.arange(7)), a)
        x = np.linspace(-0.2, 8.2, 135)
        y = np.linspace(-0.4, 6.1, 140)
        b = surface(a, x, y)
        np.testing.assert_array_equal(b[20:125, 10:65], surface(a, x[10:65], y[20:125]))
        self.assertGreaterEqual(b.min(), a.min())
        self.assertLessEqual(b.max(), a.max())
        self.assertFalse(surface(a * 0, x, y).any())

    def test_slope_at_knot(self):
        a = np.tile([300.0, 120.0, 55.0, 60.0], (4, 1))
        x = 1 + np.arange(-1, 2) * 0.00001
        for line in (surface(a, x, [1])[0], surface(a.T, [1], x)[:, 0]):
            self.assertLess(abs(np.diff(line, n=2)[0]) / 0.00001, 0.04)
            self.assertTrue(np.all(np.diff(line) < 0))

    def test_distant_filter(self):
        a = np.indices((40, 60)).sum(0) % 2
        b = lowpass(a, 4)
        self.assertLess(np.ptp(b), 0.01)
        np.testing.assert_array_equal(lowpass(a[3:, 7:], 4)[4:-4, 4:-4], b[7:-4, 11:-4])

    def test_glacial_cut_and_exposure(self):
        z = np.indices((10, 10))[1] * 420.0
        w = SimpleNamespace(seed=42, h=2000, data={"z": z})
        x = np.arange(7000, 7520, 4)[None, :]
        y = x.T + 1300
        cut = np.full((y.size, x.size), 300.0)
        dry = cut * 0
        a = bedforms(w, x, y, cut, dry, dry)
        self.assertGreater(np.ptp(a), 5)
        self.assertFalse(bedforms(w, x, y, dry, dry, dry).any())
        self.assertLess(np.ptp(bedforms(w, x, y, cut, cut, dry)), 1e-6)
        np.testing.assert_array_equal(
            a[5:, 3:],
            bedforms(w, x[:, 3:], y[5:], cut[5:, 3:], dry[5:, 3:], dry[5:, 3:]),
        )

    def test_spurs(self):
        z = np.indices((521, 521))[1] * 0.075
        a = dict(z=z, resistance=np.ones_like(z), ice=z * 0, water=z * 0 - 1)

        def run():
            return list(buttresses(a, np.array([300000, 240000]), 20, 42))

        rocks = run()
        self.assertTrue(rocks)
        for t, other in zip(rocks, run(), strict=True):
            np.testing.assert_array_equal(t, other)
            self.assertLessEqual(abs(t).max(), 51.2)
            edges = Counter(
                (tuple(p), tuple(q)) for tri in t for p, q in zip(tri, tri[[1, 2, 0]])
            )
            self.assertEqual(edges, Counter({(b, a): n for (a, b), n in edges.items()}))
        a["ice"][:] = 100
        self.assertFalse(run())

    def test_ring_normals(self):
        from player_scene import lit_horizon

        v = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 1], [0, 1, 0]],
            dtype="<f4",
        )
        stream = lit_horizon(v, np.arange(6, dtype=np.uint32))
        self.assertEqual(stream.strides, (24, 4))
        np.testing.assert_array_equal(stream[:, :3], v)
        np.testing.assert_array_equal(stream[[1, 2], 3:], stream[[3, 5], 3:])
        np.testing.assert_allclose(np.linalg.norm(stream[:, 3:], axis=1), 1, atol=1e-6)
