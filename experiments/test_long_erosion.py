import unittest
from types import SimpleNamespace
import numpy as np
from long_erosion import inputs, Column, evolve
from deposition import Record, OFFSHORE, ARC
import strata


class LongTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((8, 8), dtype=float)
        h = 400
        zeros = x * 0
        self.w = SimpleNamespace(n=len(x), h=h, seed=13)
        rec = Record(x.shape)
        rec.add(1, zeros + 20, OFFSHORE, True)
        rec.add(2, zeros + 1, ARC, True)
        rec.motion.advance(30 * x, 15 * y, h)
        a = dict(
            z=120 + 0.17 * h * x,
            sediment=zeros,
            fraction=zeros,
            cover_fines=zeros + 0.45,
            rain=zeros + 1.4,
            sea=zeros,
            lake=zeros,
            folds=zeros,
            alteration=zeros,
            lithology=zeros + 2,
        )
        strata.load(rec.export(np.s_[:, :]), a)
        self.w.data = a
        self.a = inputs(self.w, 1600, 1600, 30, 80)

    def simulate(self, mode="deformed", n=20):
        return evolve(self.a, Column(self.w, self.a, n, mode), n, [1, n])

    def test_budget_and_repeat(self):
        a, b = self.simulate(), self.simulate()
        for k in ("z", "removed", "fine", "gravel", "export"):
            np.testing.assert_array_equal(a[k], b[k])
        self.assertTrue((a["export"] > 0).all())
        np.testing.assert_allclose(
            a["z"],
            self.a["z"] - self.a["cover"] - a["removed"] + a["fine"] + a["gravel"],
        )
        np.testing.assert_array_equal(a["z"], a["snapshots"][20])
        np.testing.assert_array_equal(a["removed"][[0, -1]], 0)
        self.assertGreater(a["removed"].max(), 1)
        self.assertGreater(np.ptp(a["z"] - self.simulate("uniform")["z"]), 0.1)
        self.assertGreater(np.ptp(a["z"] - self.simulate("flat")["z"]), 0.01)

    def test_flat_and_closed(self):
        self.a["z"][:] = 100
        np.testing.assert_array_equal(self.simulate()["z"], 100)
        self.a["z"][0, :] = 200
        self.a["z"][-1, :] = 200
        self.a["z"][:, 0] = 200
        self.a["z"][:, -1] = 200
        self.a["z"][12, 10] = 158
        out = self.simulate()
        np.testing.assert_array_equal(out["export"], 0.0)
        self.assertGreater(out["removed"].max(), 0.0)

    def test_mantle_and_outlets(self):
        self.a["outlet"][:, 14] = True
        self.a["cover"][:] = 55
        result = self.simulate(n=1)
        np.testing.assert_array_equal(result["removed"], 0.0)
        np.testing.assert_allclose(result["z"][:, 14], self.a["z"][:, 14])

    def test_inherited_rechecked(self):
        col = Column(self.w, self.a, 240, "deformed")
        for depth in (40.0, 450.0):
            start = col.bed - depth
            rock, _ = strata.column(self.w, self.a["x"], self.a["y"])(start)
            cut, _ = col.cut(np.full_like(start, 1e-5), np.full_like(start, depth))
            from bed_erosion import efficiency

            np.testing.assert_allclose(
                cut, 1e-5 * efficiency(rock, self.a["alt"]), atol=1e-10
            )
