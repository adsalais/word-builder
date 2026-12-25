import unittest
import numpy as np
from deposition import Record, OFFSHORE, SHORE, LAND, LAKE, load, local_events, overlay
from refine import interpolate
import strata
from types import SimpleNamespace


class History(unittest.TestCase):
    def setUp(self):
        self.z = np.zeros((2, 2))
        self.stock = self.z.copy()
        self.r = Record(self.z.shape)

    def advance(self, k, add=0, source=OFFSHORE, cut=0):
        old = self.stock.copy()
        self.stock[:] = np.maximum(0, old - cut) + add
        self.r.finish(
            k,
            self.stock,
            np.minimum(old, np.maximum(0, old - cut)),
            np.maximum(0, cut - old),
            source,
        )
        loose = self.z.copy()
        solid = self.z.copy()
        for b in self.r.beds:
            loose.flat[b.cell] += b.loose
            solid.flat[b.cell] += b.solid
        np.testing.assert_allclose(self.stock, loose, atol=1e-8)
        return solid

    def test_burial_uplift_erosion(self):
        self.advance(1, 10)
        self.advance(2, 12, SHORE)
        for k in (3, 4):
            self.assertFalse(self.advance(k).any())
        np.testing.assert_array_equal(self.advance(5), 10.0)
        np.testing.assert_array_equal(self.advance(6), 16.0)
        np.testing.assert_array_equal(self.stock, 6.0)
        data = self.r.export(np.s_[:, :])
        # Tectonic displacement must move both contacts equally.
        for uplift in (0.0, 150.0):
            a = dict(z=self.z + 22 + uplift, sediment=self.stock, lithology=self.r.top)
            strata.load(dict(data, initial=self.z, uplift=self.z + uplift), a)
            a["folds"] = self.z
            w = SimpleNamespace(h=1, data=a, seed=42)
            rock, unit = strata.column(w, 0.5, 0.5)(
                np.array([16.0, 11.0, 10.0, 1.0]) + uplift
            )
            np.testing.assert_array_equal(rock, [5, 5, 16, 16])
            np.testing.assert_array_equal(unit, 7)
            epoch, src = strata.provenance(
                w, 0.5, 0.5, np.array([16.0, 11.0, 10.0, 1.0]) + uplift
            )
            np.testing.assert_array_equal(epoch, [2, 2, 1, 1])
            np.testing.assert_array_equal(src, [SHORE, SHORE, OFFSHORE, OFFSHORE])
        np.testing.assert_array_equal(self.advance(7, cut=13), 9.0)
        np.testing.assert_array_equal(self.r.top, 16)
        np.testing.assert_array_equal(self.advance(8, cut=11), 0.0)
        np.testing.assert_array_equal(self.r.top, -1)
        self.assertAlmostEqual(self.r.cemented, self.r.stripped)

    def test_reworking(self):
        self.advance(1, 15)
        self.advance(2, 15, LAND, cut=15)
        for k in range(3, 6):
            self.assertFalse(self.advance(k).any())
        np.testing.assert_array_equal(self.advance(6), 9.0)
        np.testing.assert_array_equal(self.r.top, 5)

    def test_lava(self):
        self.advance(1, 3)
        self.r.eruption(2, self.stock, self.z + 15, True)
        np.testing.assert_array_equal(self.r.top, 1)
        self.advance(2, 12, LAKE)
        for k in range(3, 7):
            self.advance(k)
        np.testing.assert_array_equal(self.r.top, 16)
        np.testing.assert_array_equal(self.r.cap, 0)
        self.advance(7, cut=13)
        np.testing.assert_array_equal(self.r.top, 1)
        np.testing.assert_array_equal(self.r.cap, 14)

    def test_pinch_out_and_invalid_records(self):
        self.advance(1, np.array([[12.0, 0], [0, 0]]))
        for k in range(2, 6):
            self.advance(k)
        data = self.r.export(np.s_[:, :])
        a = dict(z=self.z)
        load(data, a)

        def sample(x):
            ev = local_events(a, x, 0.0)
            return overlay(
                ev,
                0.0,
                np.array([[-1.0], [-4.0]]),
                np.zeros((2, x.size), dtype="u1"),
                np.zeros((2, x.size), dtype="u1"),
                interpolate,
            )[0]

        x = np.array([0.0, 0.5, 1.0])
        np.testing.assert_array_equal(sample(x), [[16, 16, 0], [16, 0, 0]])
        np.testing.assert_array_equal(sample(x[1:]), sample(x)[:, 1:])
        for name, val in [
            ("bed_height", np.nan),
            ("bed_source", 200),
            ("bed_cell", 99),
            ("bed_epoch", 0),
        ]:
            with self.assertRaises(ValueError):
                load({**data, name: np.full_like(data[name], val)}, a)
