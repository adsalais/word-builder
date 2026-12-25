import unittest
from collections import Counter
import numpy as np
from cliff_blocks import blocks, terrain_height
from joints import frame, coords, damage, plane
from fractures import envelope
from octree import index_volumes


class JointTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((641, 641), dtype=float)
        self.center = np.array([173000000, 351000000])
        z = 240 + 1.57 * (x - 320) * 0.1 + 0.08 * (y - 320) * 0.1
        self.a = dict(
            z=z,
            resistance=np.ones_like(z),
            ice=z * 0,
            water=z * 0 - 1,
            fracture=np.full_like(z, 0.72),
        )

    def test_scales(self):
        for axis in (0, 1):
            ids = np.arange(-80, 81, 16)
            q = np.full((3, len(ids)), 42.0)
            q[axis] = plane(ids, axis, 42)
            xyz = np.linalg.solve(frame(42), q)
            uv = coords(42, *xyz)
            for level in (16, 4, 1, 0.25):
                np.testing.assert_allclose(damage(42, uv, level), 1)
            q[axis] = (plane(ids, axis, 42) + plane(ids + 1, axis, 42)) / 2
            np.testing.assert_allclose(damage(42, q, 0.25), 1)

    def test_volume(self):
        pieces = list(blocks(self.a, self.center, 240, 42))
        self.assertTrue(any(split for _, _, split in pieces))
        self.assertTrue(any(key[-1] == 1 for key, _, _ in pieces))
        for _, t, _ in pieces:
            edges = Counter(
                (tuple(p), tuple(q)) for tri in t for p, q in zip(tri, tri[[1, 2, 0]])
            )
            self.assertEqual(edges, Counter({(b, a): n for (a, b), n in edges.items()}))
            v = t.reshape(-1, 3)
            d = v[:, 2] + 240 - terrain_height(self.a["z"], v[:, :2])
            self.assertLess(d.min(), -0.4)
            self.assertGreater(d.max(), 0.99)
        tris = np.concatenate([t for _, t, _ in pieces]).astype("<f4")
        nodes, refs = index_volumes(tris)
        np.testing.assert_array_equal(np.unique(refs), np.arange(len(tris)))
        top, gap = envelope(self.a["z"] - 240, tris)
        self.assertTrue((gap > 1.8).any())
        self.assertGreaterEqual((top - (self.a["z"] - 240)).min(), 0)

    def test_overlap(self):
        full = {k: t for k, t, _ in blocks(self.a, self.center, 240, 42)}
        other = {
            k: t
            for k, t, _ in blocks(
                {k: v[:, 40:] for k, v in self.a.items()},
                self.center + [2000, 0],
                241,
                42,
            )
        }
        self.assertGreater(len(full.keys() & other.keys()), 5)
        for k in full.keys() & other.keys():
            np.testing.assert_allclose(
                full[k], other[k] + [2, 0, 1], atol=1.0e-7, rtol=0
            )

    def test_water_and_flat_ground(self):
        self.a["water"][:] = 1000
        self.assertFalse(list(blocks(self.a, self.center, 240, 42)))
        self.a["water"][:] = 0
        self.a["z"][:] = 240
        self.assertFalse(list(blocks(self.a, self.center, 240, 42)))
