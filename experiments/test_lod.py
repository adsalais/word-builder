"""Fixed scene display topology, player collision and deterministic rock tests."""

import json
from pathlib import Path
import shutil
import subprocess
import unittest
import numpy as np
from lod_mesh import mesh, N, RINGS, position, validate, collision
from outcrops import near_field


class Display(unittest.TestCase):
    def test_complete_manifolds(self):
        for stage in range(4):
            self.assertAlmostEqual(validate(stage, mesh(stage))["area_m2"], 102.4**2)

    @unittest.skipUnless(
        shutil.which("node"), "optional browser index comparison needs Node"
    )
    def test_viewer_indices(self):
        src = Path(__file__).with_name("player.html").read_text()
        func = src[src.index("function indices") : src.index("function decode")]
        for level in range(4):
            code = (
                func
                + "process.stdout.write(Buffer.from(indices("
                + str(level)
                + ","
                + json.dumps(RINGS)
                + ").buffer))"
            )
            data = subprocess.check_output(["node", "-e", code])
            actual = np.frombuffer(data, "<u4").reshape(-1, 3)
            expected = mesh(level)

            def sort(a):
                start = np.argmin(a, axis=1)
                rotated = a[
                    np.arange(len(a))[:, None], (start[:, None] + np.arange(3)) % 3
                ]
                return rotated[np.lexsort(rotated.T)]

            np.testing.assert_array_equal(sort(actual), sort(expected))

    def test_morph_limit(self):
        # Check vertices and triangle interiors at the topology change.
        z = np.random.default_rng(42).standard_normal((N, N))
        for stage in (1, 2, 3):
            s, r = RINGS[stage]
            ids = mesh(stage)
            y, x = np.divmod(ids, N)
            mask = (
                np.maximum(abs(x.astype(int) - 512), abs(y.astype(int) - 512)) <= r
            ).all(1)
            p = ids[mask]
            y, x = np.divmod(p, N)
            self.assertEqual(len(p), 2 * (2 * r // s) ** 2)
            heights = position(z, p, stage, 0)
            # Parent surface is triangular, not bilinear.
            u = x.mean(1) / (2 * s)
            v = y.mean(1) / (2 * s)
            i, j = v.astype(int), u.astype(int)
            u -= j
            v -= i
            parent = z[:: 2 * s, :: 2 * s]
            exact = (
                parent[i, j] * (1 - np.maximum(u, v))
                + parent[i + 1, j + 1] * np.minimum(u, v)
                + parent[i + 1, j] * np.maximum(0, v - u)
                + parent[i, j + 1] * np.maximum(0, u - v)
            )
            np.testing.assert_allclose(heights.mean(1), exact, atol=1e-11)
            np.testing.assert_array_equal(position(z, p, stage, 1), z.ravel()[p])
            np.testing.assert_allclose(
                position(z, p, stage, 0.5), 0.5 * (heights + z.ravel()[p])
            )
            old = np.unique(mesh(stage - 1))
            self.assertTrue(np.isin(old, ids).all())
            np.testing.assert_array_equal(position(z, old, stage, 0), z.ravel()[old])

    def test_collision_pinned_and_hidden_ridge(self):
        z = np.zeros((N, N))
        z[512, 513] = 9
        ids = np.unique(mesh(3))
        self.assertIn(512 * N + 513, ids)
        self.assertFalse(z.ravel()[mesh(2)].any())
        for t in (0, 0.25, 0.5, 0.75, 1):
            self.assertAlmostEqual(
                position(z, np.array([512 * N + 513]), 3, t)[0], 9 * t
            )
            self.assertAlmostEqual(collision(z, 51.3, 51.2), 9)
        self.assertGreaterEqual(0.1 * RINGS[-1][1] - 3, 25)
        self.assertAlmostEqual(collision(z, 51.275, 51.225), 4.5)
        with self.assertRaises(ValueError):
            collision(z, -1, 0)

    def test_outcrop_edges(self):
        def patch(left, right):
            x = (np.arange(left, right)[None, :] + 2500000) * 0.1
            y = (np.arange(81)[:, None] + 7700000) * 0.1
            w = np.ones((81, right - left))
            return near_field(
                x,
                y,
                10 * w,
                42,
                100,
                w,
                0.1 * w,
                100 * w,
                100 * w,
                0.5 * w,
                w,
                0.6 * w,
                0.5 * w,
            )

        full = patch(0, 200)
        self.assertGreater(full[1].max(), 0.3)
        for a, b in ((0, 86), (86, 200)):
            for result, whole in zip(patch(a, b), full):
                np.testing.assert_array_equal(result, whole[:, a:b])
