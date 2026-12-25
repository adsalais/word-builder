import unittest
import numpy as np
from engine import World
import materials as m
from material_probe import trial
from refine import FIELDS
from hydro_levels import inherited
from test_hydro_levels import Plane


class Materials(unittest.TestCase):
    def test_persistence(self):
        w = World(cells=128)
        w.step()
        a = w.atlas()
        fields = {k: a[k] for k in FIELDS}
        m.attach(a, fields)
        for key in ("lithology", "cover_type", "alteration"):
            self.assertEqual(a[key].dtype, np.uint8)
            np.testing.assert_array_equal(
                fields[key] * (255 if key == "alteration" else 1), a[key]
            )
        self.assertTrue(a["alteration"].any())
        with self.assertRaises(ValueError):
            m.attach(dict(a, material_version=42), fields)
        with self.assertRaises(ValueError):
            m.attach(dict(a, lithology=np.full_like(a["lithology"], 255)), fields)
        legacy = dict(a)
        for k in ("lithology", "cover_type", "alteration", "material_version"):
            del legacy[k]
        one, two = [{k: a[k] for k in FIELDS} for _ in range(2)]
        m.attach(legacy, one)
        m.attach(legacy, two)
        for k in one:
            np.testing.assert_array_equal(one[k], two[k])

    def test_history(self):
        lava = np.array([0, 8, 90, 120])
        rock = m.substrate(
            lava + 1100, lava * 0, lava * 0, lava, np.array([0, 0, 0, 119])
        )
        np.testing.assert_array_equal(rock, [0, 9, 2, 1])
        fresh, k = m.physical(rock, 0)
        altered, k2 = m.physical(rock, 1)
        self.assertTrue((altered > fresh).all() and (k2 > k).all())

    def test_cover(self):
        a = np.arange(7)
        c = m.surface(
            a,
            (a > 0) * 1.0,
            a == 1,
            a == 0,
            a == 2,
            (a == 3) * 50,
            (a == 4) * 25,
            (a == 5) * 20,
            (a == 6) * 20,
            (a == 6) * 19,
        )
        np.testing.assert_array_equal(c, [0, 10, 11, 12, 13, 14, 15])

    def test_all_rocks(self):
        runs = [trial(i) for i in range(m.ROCK_COUNT)]
        self.assertEqual(len(set(r["cut"].mean() for r, _, _ in runs)), m.ROCK_COUNT)
        self.assertGreater(runs[9][0]["cut"].mean(), runs[0][0]["cut"].mean())
        self.assertGreater(runs[6][2].mean(), runs[0][2].mean())
        self.assertGreater(
            runs[3][1]["weathered"].mean(), runs[0][1]["weathered"].mean()
        )

    def test_gravel_through_levels(self):
        w = Plane()
        w.data = dict(w.data, mat_fines=np.full((128, 128), 0.3))
        x = np.arange(100) * 100 + 10000000
        a = inherited(w, x, x)
        self.assertGreater(a["gravel"].max(), 0)
        self.assertTrue((a["alluvium"] >= a["gravel"]).all())
        np.testing.assert_allclose(
            a["alluvium"] - a["incision"], a["sediment_exchange"], atol=1e-14
        )
