import unittest
import numpy as np
import test_long_erosion as fixture
from long_erosion import Column, evolve


class ActiveTest(unittest.TestCase):
    def setUp(self):
        f = fixture.LongTest()
        f.setUp()
        self.a = f.a
        self.c = Column(f.w, self.a, 12, "deformed")

    def sim(self, dz):
        return evolve(self.a, self.c, 12, [6, 12], uplift=dz)

    def test_translation(self):
        base = self.sim(None)
        dz = np.full_like(self.a["z"], 24.0)
        moved = self.sim(dz)
        for k in ("removed", "fine", "gravel", "export"):
            np.testing.assert_allclose(base[k], moved[k], atol=1e-8)
        np.testing.assert_allclose(moved["snapshots"][6], base["snapshots"][6] + 12)

    def test_tilt(self):
        dz = (self.a["x"] - 1600) * 0.05 + 0 * self.a["y"]
        self.a["outlet"][10, 10] = True
        d = self.sim(dz)
        np.testing.assert_array_equal(d["z"], self.sim(dz)["z"])
        self.assertGreater(abs(d["removed"] - self.sim(None)["removed"]).max(), 0.01)
        dz[10, 10] = 0
        np.testing.assert_allclose(
            d["z"], self.c.bed + dz - d["removed"] + d["fine"] + d["gravel"]
        )

    def test_invalid(self):
        for dz in (np.zeros(1), self.a["z"] * np.nan):
            with self.assertRaises(ValueError):
                self.sim(dz)
