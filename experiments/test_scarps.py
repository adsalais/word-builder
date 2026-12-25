import unittest
import numpy as np
from scarps import evolve, HALO, slide


class ScarpTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((125, 155), dtype=float)
        self.z = 200 + 0.65 * x + 2 * np.sin(y / 7)
        self.active = np.ones_like(x)
        self.rate = 9 * self.active
        # The upper bed dips more slowly than the surface.
        self.cap = 232 + x * 0.16
        self.joint = 0.25 + 0.22 * np.sin(y / 6)

    def simulate(self, region=np.s_[:, :], stability=1):
        def rock(z):
            return (z >= self.cap[region]).astype(float), self.joint[region]

        return evolve(
            self.z[region], self.rate[region], self.active[region], rock, stability
        )

    def test_budget_and_failure(self):
        a = self.simulate()
        self.assertGreater(a["failed"].max(), 0)
        self.assertGreater(a["talus"].max(), 0)
        self.assertGreaterEqual(a["talus"].min(), 0)
        self.assertAlmostEqual(a["failed"].sum(), a["talus"].sum(), places=8)
        self.assertAlmostEqual((a["delta"] + a["cut"]).sum(), 0, places=7)
        self.assertFalse(self.simulate(stability=100)["failed"].any())

    def test_closed_edges(self):
        deposit = np.zeros_like(self.z)
        deposit[0, 0] = 70
        moved = slide(self.z, deposit, self.active)
        self.assertAlmostEqual(moved.sum(), 70)
        self.assertFalse(moved[-1, :].any())
        self.assertFalse(moved[:, -1].any())

    def test_overlap(self):
        full = self.simulate()
        cropped = self.simulate(np.s_[4:-5, 8:-9])
        for name in full:
            np.testing.assert_array_equal(
                full[name][4 + HALO : -5 - HALO, 8 + HALO : -9 - HALO],
                cropped[name][HALO:-HALO, HALO:-HALO],
            )

    def test_protected(self):
        self.active[:] = 0
        for a in self.simulate().values():
            self.assertFalse(a.any())

    def test_hard_cap(self):
        a = self.simulate()
        hard = self.z >= self.cap
        self.assertGreater(a["cut"][~hard].mean(), a["cut"][hard].mean())
        self.assertGreater(abs(np.diff(self.z + a["delta"], axis=1)).max(), 5)

    def test_synthetic_height_range(self):
        from midrelief import reconstruct
        from scarp_probe import measure

        x = np.arange(128)[None, :] * 4
        z = np.tile(x * 0.25 + 10.0, (32, 1))
        a = np.ones_like(z)
        u = np.arange(4, 120, 0.125)
        for rate, lo, hi in ((0.65, 4.9, 5.2), (11.9, 95, 101)):
            result = evolve(
                z, rate * a, a, lambda bed: ((bed > 74).astype(float), a * 0)
            )
            h = reconstruct(z + result["delta"], u, np.array([16]))[0]
            start, end = measure(u * 4, h)
            self.assertTrue(lo < h[end] - h[start] < hi)
