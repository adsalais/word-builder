import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from test_migration import Valley
from terrain import Reaches
from sediment_probe import verify


def fork():
    w = Valley()
    w.key = "test"
    a = w.data
    a["river"][:] = False
    a["lake"] = np.zeros_like(a["sea"])
    # Two branches enter the same downstream reach. The northern one crosses a lake.
    a["river"][31, 29] = a["river"][29, 30] = a["river"][31, 30] = True
    a["step"][29:31, 30] = a["z"].shape[1] + 64
    a["lake"][30, 30] = True
    a["sea"][31, 31] = True
    w.reaches = Reaches(w)
    w.reaches.bend[:] = 180.0
    return w.reaches


class NetworkTests(unittest.TestCase):
    def test_junction(self):
        r = fork()
        n = r.network
        self.assertEqual(n.parents[2], [0, 1])
        self.assertEqual(n.links[0], (2, 1, "reach"))
        self.assertEqual(n.links[2], (None, 0, "sea"))
        r.path(2)
        self.assertEqual(list(r.paths), [2])
        self.assertTrue((n.trap[0] > 0).all())
        np.testing.assert_allclose(n.inlet[2], n.export[1] + n.export[0] * [0.78, 0.24])
        self.assertLess(verify(n)["max_residual_m3"], 1.0e-7)
        for log in r.bank_records[2]:
            self.assertAlmostEqual(
                log["input_m3"] + log["cut_m3"],
                log["deposited_m3"] + log["export_m3"],
                places=7,
            )

    def test_order_and_cache(self):
        r = fork()
        r.path(2)
        b = fork()
        for i in [1, 0, 2]:
            b.path(i)
        np.testing.assert_array_equal(r.network.export, b.network.export)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "network.npz"
            b.network.save(p)
            a = fork()
            a.network.load(p)
            self.assertFalse(a.paths)
            for epoch in range(9):
                np.testing.assert_array_equal(a.points(2, epoch), b.points(2, epoch))
            self.assertEqual(list(a.paths), [2])
            c = fork()
            c.feedback = False
            with self.assertRaises(ValueError):
                c.network.load(p)

    def test_upstream_change(self):
        a, b = fork(), fork()
        b.bend[0] = 0
        a.path(2)
        b.path(2)
        self.assertGreater(abs(a.network.inlet[2] - b.network.inlet[2]).max(), 0.0)
        np.testing.assert_array_equal(a.network.export[1], b.network.export[1])
        self.assertGreater(abs(a.network.stock[2] - b.network.stock[2]).max(), 0.0)

    def test_cycle_rejected(self):
        w = Valley()
        w.data["step"][31, 31] = -1
        with self.assertRaises(ValueError):
            Reaches(w)
