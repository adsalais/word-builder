import unittest
from types import SimpleNamespace
import numpy as np
from bed_motion import thickness, Motion
from deposition import Record, OFFSHORE, LAND, load
from refine import interpolate
import strata


class Deformation(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((6, 6), dtype=float)
        self.x = x
        self.zero = x * 0
        self.r = Record(x.shape)
        self.r.add(1, x * 0 + 25, OFFSHORE, True)
        self.r.motion.advance(40 * x + 17 * y, 12 * x, 1000)
        self.r.add(2, x * 0 + 10, LAND, True)
        self.file = self.r.export(np.s_[:, :])
        a = dict(z=x * 0 + 35, sediment=x * 0, lithology=x * 0 + 5, folds=x * 0)
        strata.load(self.file, a)
        self.world = SimpleNamespace(data=a, h=1000, seed=17)

    def test_age(self):
        q = self.file["bed_motion"]
        self.assertTrue(q[14, 0] > 0 and q[14, 2] > 0)
        self.assertFalse(q[36:].any())
        # Recent bed stays 10 m thick across the older fold.
        x = np.linspace(1800, 3500, 100)
        epoch, _ = strata.provenance(
            self.world, x, 2450, np.array([25.1, 24.9])[:, None]
        )
        np.testing.assert_array_equal(epoch[0], 2)
        np.testing.assert_array_equal(epoch[1], 1)
        self.assertGreater(np.ptp(strata.provenance(self.world, x, 2450, 0.0)[0]), 0)

    def test_uniform_and_reversible(self):
        m = Motion(self.x.shape)
        ids = np.arange(self.x.size)
        old = m.snapshot(ids)
        for dz in [self.x * 9, 80 - self.x * 9]:
            m.advance(dz, self.zero, 1000)
        self.assertFalse(m.encode(ids, old).any())

    def test_volume_and_step(self):
        a = self.zero.copy()
        a[2, 2] = 42
        q = np.zeros((*a.shape, 3), dtype="i1")
        q[2, 2] = [100, 77, 127]
        q = (q, np.full_like(a, 0.26))
        x = 1 + (np.arange(256) + 0.5) / 128
        surface = thickness(a, q, x, x[:, None], interpolate)
        self.assertGreaterEqual(surface.min(), 0)
        self.assertAlmostEqual(surface.sum() / 128**2, 42, places=10)
        self.assertGreater(np.abs(np.diff(surface, axis=1)).max(), 4)
        np.testing.assert_array_equal(thickness(a, q, self.x, self.x.T, interpolate), a)

    def test_overlap_and_identity(self):
        x = np.arange(1510.0, 4710.0, 40)
        y = np.arange(1630.0, 4100.0, 60)[:, None]
        z = np.arange(-8.0, 36.0, 2)[:, None, None]
        for fn in (strata.provenance, lambda w, x, y, z: strata.column(w, x, y)(z)):
            whole = fn(self.world, x, y, z)
            part = fn(self.world, x[26:61], y[20:35], z)
            for original, tile in zip(whole, part):
                np.testing.assert_array_equal(original[:, 20:35, 26:61], tile)
        epoch, source = strata.provenance(self.world, x, y, z)
        rock, _ = strata.column(self.world, x, y)(z)
        np.testing.assert_array_equal(rock[epoch == 1], 16)
        np.testing.assert_array_equal(rock[epoch == 2], 5)

    def test_invalid_motion(self):
        with self.assertRaises(ValueError):
            load(dict(self.file, bed_motion=np.array([1])), dict(z=self.x))
