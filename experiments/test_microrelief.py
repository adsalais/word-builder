"""Checks for the two display-only rings, mineral map and stone wear."""

import unittest
from pathlib import Path
import numpy as np
import shutil
import subprocess
import json
from lod_mesh import RINGS, N, position
from player_scene import fine_material, stone_normals
from fractures import worn_cap


class Microrelief(unittest.TestCase):
    @unittest.skipUnless(
        shutil.which("node"), "requires Node to inspect the WebGL index buffer"
    )
    def test_refined_mesh(self):
        src = Path(__file__).with_name("player.html").read_text()
        js = src[src.index("function indices") : src.index("function decode")]
        js += (
            "process.stdout.write(Buffer.from(displayIndices(3,"
            + json.dumps(RINGS)
            + ").buffer));"
        )
        raw = subprocess.check_output(["node", "-e", js])
        ids = np.frombuffer(raw, "<u4").reshape(-1, 3).astype(np.int64)
        extra = ids - N * N
        x = np.where(extra >= 0, extra % 801 + 1648, (ids % N) * 4)
        y = np.where(extra >= 0, extra // 801 + 1648, (ids // N) * 4)
        self.assertLess(extra.max(), 801**2)
        self.assertFalse(((extra >= 0) & (x % 4 == 0) & (y % 4 == 0)).any())
        area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (y[:, 1] - y[:, 0]) * (
            x[:, 2] - x[:, 0]
        )
        self.assertTrue((area > 0).all())
        self.assertEqual(area.sum(), 2 * 4096**2)
        # An interior edge must occur in both directions with identical vertex IDs.
        a = ids.ravel()
        b = np.roll(ids, -1, axis=1).ravel()
        edge = np.arange(0, N - 1, 8)
        border = np.concatenate(
            [edge, edge * N + N - 1, N * N - 1 - edge, N * (N - 1 - edge)]
        )
        a = np.r_[a, np.roll(border, -1)]
        b = np.r_[b, border]
        fw = a < b
        k = np.sort((a[fw] << 24) + b[fw])
        self.assertTrue((np.diff(k) > 0).all())
        np.testing.assert_array_equal(k, np.sort((b[~fw] << 24) + a[~fw]))
        # All new triangles interpolate the current 10 cm triangular surface
        # at zero displacement, including halfway through the parent morph.
        mask = (extra >= 0).any(1)
        x, y = x[mask] / 4, y[mask] / 4
        z = np.random.default_rng(42).standard_normal((N, N))
        for t in (0.0, 0.5, 1.0):

            def height(x, y):
                idx = x.astype(int) + N * y.astype(int)
                u, v = x % 1, y % 1

                def h(i):
                    return position(z, i, 3, t)

                return (
                    h(idx) * (1 - np.maximum(u, v))
                    + h(idx + N + 1) * np.minimum(u, v)
                    + h(idx + 1) * np.maximum(0, u - v)
                    + h(idx + N) * np.maximum(0, v - u)
                )

            np.testing.assert_allclose(
                height(x, y).mean(1), height(x.mean(1), y.mean(1)), atol=1e-11
            )

    def test_material(self):
        a = {
            k: np.full((1025, 1025), x)
            for k, x in zip(
                ("resistance", "fracture", "fines", "weathered"), (0.5, 0, 0.2, 0.01)
            )
        }
        m = fine_material(a)
        self.assertEqual(m.shape, (257, 257, 4))
        np.testing.assert_array_equal(m[0, 0], [128, 0, 255, 89])

    def test_bevels_and_normals(self):
        cube = [[*n, 1] for n in np.vstack((np.eye(3), -np.eye(3)))]

        def volume(t):
            a, b, c = t.transpose(1, 0, 2)
            return np.sum(a * np.cross(b, c)) / 6

        worn = worn_cap(cube, 1, np.random.default_rng(3))
        fresh = worn_cap(cube, 0, np.random.default_rng(3))
        self.assertLess(volume(worn), volume(fresh))
        self.assertGreater(volume(worn), 0)
        t = np.concatenate([worn, fresh]).astype("<f4")
        normals = stone_normals(
            t,
            dict(
                cliff_triangles=len(fresh),
                spur_triangles=0,
                wall_triangles=0,
                chip_triangles=0,
            ),
        )
        self.assertFalse(normals[len(worn) :].any())
        np.testing.assert_allclose(
            np.linalg.norm(normals[: len(worn), :, :3].astype(float), axis=2),
            127,
            atol=1,
        )
