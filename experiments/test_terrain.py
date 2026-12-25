"""Small deterministic tests without an external atlas."""

import unittest
import midrelief
from pathlib import Path
import tempfile
import numpy as np
from terrain import Terrain, geology, gullies
from octree import build


class Detail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = np.indices((128, 128))
        z = 300 + 2500 * np.sin(x * 0.84) + 2300 * np.cos(y * 0.55)
        a = np.ones_like(z)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "fixture.npz"
            np.savez(
                src,
                z=z,
                seed=7,
                spacing=8000,
                sediment=np.where(x % 3 == 0, 0, 20.0),
                q=a * 1e6,
                erodibility=a,
                permeability=a * 0.4,
                aquifer=a * 60,
                river=(x == 10) & (y == 10),
                lake=x < 0,
                sea=y < 0,
                step=a.astype(int),
                width=10 * a,
                channel_depth=2 * a,
                water=a * 0,
                rain=a,
                folds=a * 0,
            )
            cls.world = Terrain(src)

    def test_geology(self):
        y, x = np.indices((100, 100))
        hard, joint, block, layer = geology(100 * x, 100 * y, 10 * y, y * 0, 42)
        for v in (hard, joint, block, layer):
            self.assertGreater(np.ptp(v), 0)
        self.assertFalse(gullies(np.ones_like(hard), 31.25, hard).any())

    def test_runoff_halo(self):
        w = self.world
        a = w.window(5, 2001, 2001, 140, 80)
        b = w.window(5, 2030, 2020, 28, 40)
        for k in ("z", "scour", "layer", "fracture", "delta", "eligible"):
            np.testing.assert_array_equal(a[k][..., 19:59, 29:57], b[k])

    def test_profile(self):
        r = self.world.reaches
        r.bend[:] = 0
        r.ends[2] = (np.array([120.0]), np.array([120.0]))
        points = r.points(0)
        x, y = points[8, :2]
        z, water = r.carve(
            np.array([[x]]),
            y + np.array([[-5.0], [0.0], [5.0]]),
            np.full((3, 1), 124.0),
        )
        np.testing.assert_array_equal(z[:, 0], [120, 118, 120])
        np.testing.assert_array_equal(water[:, 0], [120] * 3)

    def test_mixed_seam(self):
        w = self.world
        before = w.plan[6].copy()
        try:
            w.plan[6][:] = True
            w.plan[6][:, 16:] = False
            patch = w.window(6, 4096 - 24, 4096, 48, 20)
            self.assertTrue((patch["eligible"][:, 23:] == 0).all())
            self.assertTrue((patch["eligible"][:, 16] == 1).all())
            self.assertFalse(patch["change"][:, 23:].any())
            x = np.arange(-2, 3) * 100 + 512000000
            y = x + 21000000
            np.testing.assert_array_equal(
                w.sample(x, y, cap=6)["z"], w.sample(x, y, cap=5)["z"]
            )
        finally:
            w.plan[6] = before

    def test_hillslope_budget(self):
        y, x = np.indices((80, 90), dtype=float)
        one = np.ones_like(x)
        dry = one * 0
        z = 0.6 * x + 0.08 * abs(y - 42)
        move = midrelief.redistribute(z, 2, one, one, one)
        self.assertAlmostEqual(move.sum(), 0, places=10)
        self.assertGreater(move[:, 0].sum(), 0)
        self.assertFalse(midrelief.redistribute(z, 2, dry, one, one).any())
        self.assertFalse(midrelief.redistribute(z, 2, one, one, dry).any())
        hard = midrelief.redistribute(z, 2, one, one * 0.2, one)
        self.assertLess(abs(hard).sum(), abs(move).sum())

    def test_hillslope_overlap(self):
        x = (510000 + np.arange(240) * 1.5)[None, :]
        y = x.T + 122.375
        a = midrelief.sample(self.world, x, y, 1500)
        b = midrelief.sample(self.world, x[:, 15:180], y[12:114], 1500)
        np.testing.assert_array_equal(a[12:114, 15:180], b)
        self.assertGreater(np.ptp(a), 1)
        np.testing.assert_array_equal(a, midrelief.sample(self.world, x, y, 100))
        self.assertFalse(midrelief.sample(self.world, x, y, 32000).any())

    def test_octree(self):
        a = build(self.world, 1, 31000, 31000)
        b = build(self.world, 1, 31001, 31000)
        np.testing.assert_array_equal(a["z"][:, -1], b["z"][:, 0])
        f = a["triangles"]
        for node in a["nodes"]:
            if node["level"]:
                self.assertGreater(node["mask"], 0)
                self.assertLessEqual(
                    node["first"] + int(node["mask"]).bit_count(), len(a["nodes"])
                )
            else:
                verts = a["vertices"][f[node["face"] : node["face"] + node["count"]]]
                self.assertTrue((verts[..., 2] >= node["z"] * 6.4 - 1e-8).all())
                self.assertTrue((verts[..., 2] <= (node["z"] + 1) * 6.4 + 1e-8).all())
        v = a["vertices"][f]
        area = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])[:, 2] / 2
        self.assertAlmostEqual(area.sum(), 12.8**2)
