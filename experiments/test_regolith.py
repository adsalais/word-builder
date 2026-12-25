import unittest
import numpy as np
from regolith import evolve, HALO


class Soil(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.fields = [rng.random((72, 95)) for _ in range(7)]
        self.fields.append(self.fields[0] < 0.05)

    def test_budget(self):
        b = evolve(*self.fields)
        for k in ("fines", "gravel", "weathered", "transport"):
            self.assertGreaterEqual(b[k].min(), 0.0)
        released = b["weathered"] + b["initial_cover"]
        np.testing.assert_allclose(b["bedrock"] + released, self.fields[0], atol=1e-14)
        self.assertAlmostEqual(
            (b["gravel"] + b["fines"] - released).sum(), 0, places=11
        )
        self.assertAlmostEqual((b["z"] - self.fields[0]).sum(), 0, places=11)

    def test_halo(self):
        a = evolve(*self.fields)
        for x in (0, 25, 11):
            b = evolve(*(q[:, x : x + 68] for q in self.fields))
            for k in b:
                np.testing.assert_array_equal(
                    b[k][:, HALO:-HALO], a[k][:, x + HALO : x + 68 - HALO]
                )

    def test_ice(self):
        self.fields[-1][:] = True
        a = evolve(*self.fields, frozen=True)
        for k in ("gravel", "fines", "transport", "weathered"):
            self.assertFalse(a[k].any())
        np.testing.assert_array_equal(a["z"], self.fields[0])

    def test_sorting(self):
        z = np.broadcast_to(np.arange(50) * 0.04, (7, 50))
        one = np.ones_like(z)
        a = evolve(z, one, one, one, one, one, one * 0, z < 0, steps=1)
        self.assertGreater(a["fines"][2, 0], a["fines"][2, -1])
        np.testing.assert_array_equal(a["gravel"][:, 0], a["gravel"][:, -1])
