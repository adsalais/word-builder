import unittest
import numpy as np
from bed_erosion import Profile, efficiency
from materials import LUT
from midrelief import Hillslope, redistribute
from refine import transport, UNIT


class Erosion(unittest.TestCase):
    def setUp(self):
        self.zero = np.zeros((20, 30))
        self.one = self.zero + 1
        self.p = Profile(self.zero.astype("u1"), self.zero, 8.0)
        self.p.add(self.zero, self.zero + 0.1, 16)
        self.p.add(self.zero + 0.1, self.zero + 0.3, 5)

    def test_crossing(self):
        # Exhaust a mudstone bed, then sandstone, then 12 cm of granite.
        budget = sum(h / efficiency(i, 0) for h, i in ((0.1, 16), (0.2, 5), (0.12, 0)))
        cut, fine = self.p.cut(budget * self.one, 0.0)
        np.testing.assert_allclose(cut, 0.42)
        np.testing.assert_allclose(fine, 0.1 * 0.88 + 0.2 * 0.70 + 0.12 * 0.28)
        start = self.zero.copy()
        acc = self.zero.copy()
        for _ in range(7):
            c, f = self.p.cut(budget * self.one / 7, start)
            start += c
            acc += f
        np.testing.assert_allclose(cut, start)
        np.testing.assert_allclose(fine, acc)

    def test_integer_budget(self):
        r = 20
        stock = np.zeros((2, *self.zero.shape), dtype=np.int64)
        z = self.zero.copy()
        z[:, 15:] = 120
        a, final, converted, edges = transport(
            z,
            stock,
            self.one,
            self.one.astype(np.int64) * 1024,
            self.zero.astype(int),
            r,
            np.s_[0:20, 0:30],
            profile=self.p,
        )
        self.assertEqual(int(a.sum()), int(z.sum() * UNIT * r * r))
        np.testing.assert_array_equal(final.sum((1, 2)), converted.sum((1, 2)))
        self.assertGreater(final[1].sum(), 0)
        self.assertGreater(final[0].sum(), 0)

    def test_mantle_and_storm_budget(self):
        y, x = np.indices(self.zero.shape)
        z = x * 0.55 + np.sin(0.33 * y)
        cover = np.where(y < 10, 6.0, 0.015)
        state = Hillslope(self.p, cover, self.one * 0.25)
        mobile = self.one.copy()
        mobile[:, 0] = 0
        change = self.zero.copy()
        for i in range(6):
            change += redistribute(z + change, 2, self.one, self.one, mobile, state)
            self.assertAlmostEqual(change.sum(), 0.0, places=10)
            self.assertGreaterEqual(min(state.coarse.min(), state.fine.min()), 0.0)
            np.testing.assert_allclose(
                change, state.fine + state.coarse - cover - state.removed, atol=1e-12
            )
            self.assertAlmostEqual(
                state.fine.sum(), cover.sum() * 0.25 + state.generated.sum(), places=9
            )
            if i == 0:
                self.assertFalse(state.removed[:10].any())
        self.assertFalse(change[:, 0].any())
        self.assertGreater(state.removed.max(), 0.3)

    def test_resistance(self):
        hard = Profile(self.zero.astype("u1"), self.zero, 2.0)
        weak = Profile(np.full(self.zero.shape, 16, dtype="u1"), self.zero, 2.0)
        for p, index in [(hard, 0), (weak, 16)]:
            cut, fines = p.cut(self.one, 0)
            np.testing.assert_allclose(fines, cut * LUT["fines"][index])
        self.assertGreater(
            weak.cut(self.one, 0)[0].mean(), hard.cut(self.one, 0)[0].mean()
        )

    def test_motion_changes_incision_without_changing_initial_relief(self):
        from types import SimpleNamespace
        import deposition
        import strata
        from bed_erosion import build

        y, x = np.indices((6, 6), dtype=float)
        rec = deposition.Record(x.shape)
        rec.add(1, np.full_like(x, 2.0), deposition.OFFSHORE, True)
        rec.motion.advance(70 * x, y * 0, 1000)
        rec.add(2, np.full_like(x, 0.2), deposition.ARC, True)
        fields = dict(
            z=x * 0 + 100,
            sediment=x * 0,
            folds=x * 0,
            alteration=x * 0,
            lithology=x * 0 + 2,
            spacing=1000,
        )
        strata.load(rec.export(np.s_[:, :]), fields)
        w = SimpleNamespace(h=1000, data=fields, seed=12)
        u = np.arange(1510.0, 4510.0, 20)[None, :]
        v = np.arange(2000.0, 4000.0, 100)[:, None]

        def run(x, y):
            surface = x * 0 + y * 0 + 100
            return build(w, x, y, surface, 5.0).cut(surface * 0 + 4.5, 0.0)

        full = run(u, v)
        cropped = run(u[:, 20:90], v[2:-4])
        for a, b in zip(full, cropped):
            np.testing.assert_array_equal(a[2:-4, 20:90], b)
        fields.pop("bed_motion")
        ref = run(u, v)
        self.assertGreater(abs(full[0] - ref[0]).max(), 0.01)
        self.assertGreater(abs(full[1] - ref[1]).max(), 0.01)
