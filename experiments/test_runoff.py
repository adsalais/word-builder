import unittest
import numpy as np
from runoff import HALO, event


class Rain(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((88, 123))
        self.z = (
            0.013 * x
            + 0.03 * np.sin(0.3 * y)
            + np.random.default_rng(42).normal(0, 0.01, x.shape)
        )
        one = np.ones_like(self.z)
        self.soil = dict(
            z=self.z, fines=0.05 * one, gravel=0.08 * one, bedrock=self.z - 0.13
        )
        self.args = [one, one * 0.2, one * 0.6, one * 0.23, one * 1.7, x > 115]

    def test_budget(self):
        b = event(self.soil, *self.args)
        for k in (
            "fines",
            "gravel",
            "ponded",
            "to_water",
            "incision",
            "infiltrated",
            "hydraulic_load",
        ):
            self.assertGreaterEqual(b[k].min(), 0.0)
            self.assertGreater(b[k].max(), 0.0)
        self.assertAlmostEqual(
            (b["rain_input"] - b["ponded"] - b["infiltrated"] - b["to_water"]).sum(),
            0,
            places=11,
        )
        self.assertAlmostEqual((b["z"] - self.z).sum(), 0, places=11)
        self.assertAlmostEqual((b["gravel"] - self.soil["gravel"]).sum(), 0, places=11)
        self.assertAlmostEqual(
            (b["fines"] - self.soil["fines"] - b["incision"]).sum(), 0, places=11
        )

    def test_overlap(self):
        a = event(self.soil, *self.args)
        for i in (0, 15, 32):
            cut = np.s_[:, i : i + 88]
            b = event(
                {k: v[cut] for k, v in self.soil.items()}, *(v[cut] for v in self.args)
            )
            for k in a:
                np.testing.assert_array_equal(
                    a[k][cut][:, HALO:-HALO], b[k][:, HALO:-HALO]
                )

    def test_driver_controls(self):
        self.args[0] *= 0
        b = event(self.soil, *self.args)
        self.assertGreater(b["hydraulic_load"].max(), 0)
        self.assertEqual(b["runoff"].max(), 0)
        self.args[4] *= 0
        a = event(self.soil, *self.args)
        self.assertEqual(a["hydraulic_load"].max(), 0)
        self.args[0][:] = 1
        self.args[1][:] = 0
        low = event(self.soil, *self.args)
        self.args[1][:] = 1
        high = event(self.soil, *self.args)
        self.assertGreater(low["runoff"].sum(), high["runoff"].sum())
        self.assertFalse(high["hydraulic_load"][self.args[-1]].any())
