import unittest
from collections import Counter
import numpy as np
from fractures import solid, volumes, envelope, seams
from player_scene import shifts
from octree import index_volumes


class Rocks(unittest.TestCase):
    def test_column(self):
        cube = solid([[*n, 1] for n in np.vstack((np.eye(3), -np.eye(3)))])
        self.assertEqual(len(cube), 12)
        top, gap = envelope(np.zeros((31, 31)), cube + [0.013, 0.018, 1.4])
        self.assertAlmostEqual(top[15, 15], 2.4)
        self.assertAlmostEqual(gap[15, 15], 0.4)
        self.assertEqual(gap[0, 0], 0)
        _, gap = envelope(
            np.zeros((31, 31)), np.concatenate((cube, cube + [0.013, 0.018, 1.4]))
        )
        self.assertEqual(gap[15, 15], 0)

    def test_closed_and_repeatable(self):
        a = {
            k: np.zeros((41, 41))
            for k in ("clasts", "z", "resistance", "fracture", "water")
        }
        a["clasts"][19, 22] = a["z"][19, 22] = 1.7
        a["fracture"][:] = 0.8
        tris = volumes(a, np.array([4000, 0]), 0, 42)
        self.assertGreater(len(tris), 20)
        clipped = {k: v[:, 4:] for k, v in a.items()}
        other = volumes(clipped, np.array([4200, 0]), 0, 42)
        np.testing.assert_allclose(tris, other + [0.2, 0, 0], atol=2e-7)
        edges = Counter(
            (tuple(p), tuple(q)) for tri in tris for p, q in zip(tri, tri[[1, 2, 0]])
        )
        self.assertEqual(edges, Counter({(b, a): n for (a, b), n in edges.items()}))
        a["water"][:] = 2
        self.assertEqual(len(volumes(a, np.array([4000, 0]), 0, 42)), 0)

    def test_octants(self):
        tris = np.array(
            [[[-1, -1, -1], [1, 1, 1], [-1, 1, 1]], [[1, 1, 1], [2, 1, 1], [1, 2, 1]]]
        )
        nodes, refs = index_volumes(tris, 1)
        self.assertEqual(nodes[0].tolist(), [255, 1, 0])
        self.assertEqual(refs.tolist(), [0] * 8 + [1])
        with self.assertRaises(ValueError):
            index_volumes(tris + 10, 1)

    def test_links(self):
        a = {f: np.zeros((41, 41)) for f in ("water", "z", "layer", "block")}
        owners = [(20, 5, 1.0), (20, 35, 1.0)]
        self.assertEqual(len(list(seams(a, owners, 0))), 3)
        for key in a:
            a[key][20, 20] = -3 if key == "z" else 1
            self.assertFalse(list(seams(a, owners, 0)))
            a[key][20, 20] = 0

    def test_chip_support(self):
        z = np.zeros((17, 17))
        z[8, 8] = 4
        z[3, 5] = 1
        levels = shifts(z, [(3, 5)])
        self.assertEqual(levels, [[4000], [-8000], [-8000], [0]])

    def test_weak_rock_and_fragments(self):
        a = {
            f: np.zeros((101, 101))
            for f in ("water", "z", "resistance", "fracture", "clasts")
        }
        a["z"][50, 50] = a["clasts"][50, 50] = 1
        stats = {}
        anchors = []
        worn = volumes(a, np.array([0, 0]), 0, 42, stats=stats, anchors=anchors)
        self.assertGreater(stats["chips"], 0)
        self.assertEqual(len(anchors), stats["chips"])
        self.assertTrue(all(a["z"][pt] < 1 for pt in anchors))
        a["resistance"][:] = 1
        fresh = volumes(a, np.array([0, 0]), 0, 42)
        self.assertLess(worn[:, :, 2].max(), fresh[:, :, 2].max())
