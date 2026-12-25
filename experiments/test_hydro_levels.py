import unittest
import numpy as np
from hydro_levels import inherited, prolong, SIZES, PULSES, STEPS
from falls import detect


class Plane:
    shape = 128, 128
    h = 2000
    data = {
        name: np.full((128, 128), v)
        for name, v in [("rain", 1.8), ("permeability", 0.18), ("ice", 0.0)]
    }

    def sample(self, x, y, spacing, bank_margin):
        u = x[None, :] / 1000
        v = y[:, None] / 1000
        z = 0.12 * u + 4 * np.sin(v * 0.07) + np.cos(0.2 * u)
        return dict(
            z=z,
            resistance=np.full_like(z, 0.2),
            water=np.full_like(z, -np.inf),
            velocity=np.zeros_like(z),
        )


class Nested(unittest.TestCase):
    def test_remap_volume(self):
        a = np.random.default_rng(42).random((8, 11))
        for factor in (4, 5):
            # Include every donor and its spill to neighbouring cells.
            p = np.pad(a, 2)
            v = prolong(
                p,
                np.arange(factor, (p.shape[1] - 1) * factor),
                np.arange(factor, (p.shape[0] - 1) * factor),
                factor,
            )
            self.assertAlmostEqual(a.sum(), v.sum() / factor**2, places=12)
            self.assertGreaterEqual(v.min(), 0.0)
            self.assertLessEqual(v.max(), a.max())

    def test_no_steps(self):
        for factor in (4, 5):
            x = np.arange(factor, 9 * factor)
            a = np.broadcast_to(np.arange(10, dtype=float), (10, 10))
            np.testing.assert_allclose(
                np.diff(prolong(a, x, x, factor), axis=1), 1 / factor, atol=1e-14
            )

    def test_every_level(self):
        self.assertEqual(sum(PULSES), 8)
        self.assertEqual(len(STEPS), len(SIZES))
        for k, r in enumerate(SIZES[1:], 1):
            x = 120000000 + np.arange(-39, 51) * r
            y = 121024000 + np.arange(-17, 41) * r
            a = inherited(Plane(), x, y, level=k)
            b = inherited(Plane(), x[5:-8], y[9:-6], level=k)
            for name in a:
                np.testing.assert_array_equal(a[name][9:-6, 5:-8], b[name])
            np.testing.assert_allclose(
                a["rain_input"] + a["water_exchange"],
                a["infiltrated"] + a["ponded"] + a["to_water"],
                atol=1e-14,
            )
            np.testing.assert_allclose(
                a["alluvium"] - a["incision"], a["sediment_exchange"], atol=1e-14
            )
            self.assertGreater(a["incision"].max(), 0.0)
            self.assertGreater(a["alluvium"].max(), 0.0)

    def test_free_jet(self):
        s = np.arange(501) * 0.1
        depth = np.full_like(s, 0.3)
        speed = np.full_like(s, 4.0)
        self.assertFalse(detect(s, -0.4 * s, depth, speed))
        self.assertEqual(len(detect(s, np.where(s > 20.0, 0.0, 6.0), depth, speed)), 1)

    def test_domain_edges(self):
        for factor in (4, 5):
            a = np.arange(35, dtype=float).reshape(5, 7)
            v = prolong(a, np.arange(factor * 7), np.arange(factor * 5), factor)
            self.assertAlmostEqual(v.sum() / factor**2, a.sum(), places=11)
        for start in (0, Plane.shape[0] * Plane.h * 1000 - 10000):
            x = start + np.arange(101) * 100
            a = inherited(Plane(), x, x)
            b = inherited(Plane(), x[2:-4], x[2:-4])
            for k in a:
                np.testing.assert_array_equal(a[k][2:-4, 2:-4], b[k])

    def test_regional_travel(self):
        from runoff import event

        y, x = np.indices((35, 30))
        z = 100.0 - x * 0.32
        initial = np.zeros_like(z)
        initial[17, 3] = 0.1
        empty = initial * 0
        soil = dict(z=z, bedrock=z, fines=empty, gravel=empty)
        out = event(
            soil,
            empty,
            empty,
            empty,
            z - 100,
            empty,
            x < 0,
            initial=initial,
            steps=12,
            cell=32.0,
            regional=True,
        )
        self.assertGreater(out["ponded"][:, 11:].sum(), 0.01)
        self.assertGreater(out["ponded"][16, :].sum(), 0)
        self.assertAlmostEqual(
            initial.sum(), out["ponded"].sum() + out["infiltrated"].sum()
        )
