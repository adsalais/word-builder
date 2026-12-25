import unittest
import numpy as np
from migration import bank_shape, history
from terrain import Reaches
from flood_series import series


class Valley:
    h = 2000
    n = 64
    seed = 42

    def __init__(self):
        a = np.ones((64, 64))
        self.data = dict(
            z=a * 4,
            rain=a,
            ice=a * 0,
            permeability=a * 0.2,
            sediment=a * 5,
            river=a * 0,
            erodibility=a,
            sea=a * 0 == 1,
            step=a.astype(int),
            width=45 * a,
            channel_depth=2 * a,
            water=a * 0,
            q=a * 5e9,
        )
        self.data["river"][31, 30:32] = 1
        self.reaches = Reaches(self)
        self.reaches.bend[:] = 180

    def sample(self, x, y, spacing, channels):
        z = 4 + np.sin(x[None, :] / 2e4) + np.cos(y[:, None] / 3e4)
        return dict(z=z, resistance=np.full_like(z, 0.2))


class Migration(unittest.TestCase):
    def test_junctions_and_corridor(self):
        w = Valley()
        r = w.reaches
        c, states = r.path(0)
        base = states[0][0]
        self.assertGreater(abs(states[-1][2]).max(), 1.0)
        for epoch, (p, bar, offset) in enumerate(states):
            np.testing.assert_array_equal(p[-1, :2], r.points(1, epoch)[0, :2])
            np.testing.assert_array_equal(p[[0, 1, -2, -1]], base[[0, 1, -2, -1]])
            self.assertTrue(np.all(abs(offset) <= c))
            self.assertTrue(
                (
                    np.sum(
                        np.diff(p[:, :2], axis=0) * np.diff(base[:, :2], axis=0), axis=1
                    )
                    > 0
                ).all()
            )
            np.testing.assert_allclose(
                np.linalg.norm(p[:, :2] - base[:, :2], axis=1), abs(offset), atol=1e-10
            )
            self.assertTrue((abs(bar) <= 0.48).all())
        with self.assertRaises(ValueError):
            r.points(0, 9)
        with self.assertRaises(ValueError):
            r.points(0, -1)

    def test_no_flow_or_bend(self):
        w = Valley()
        p = w.reaches.points(0, 0).copy()
        p[:, 5] = 0
        self.assertFalse(history(w, p)[1][-1][2].any())
        w.reaches.bend[:] = 0
        self.assertFalse(w.reaches.path(1)[1][-1][2].any())
        q = np.linspace(-1, 1, 501)
        shaped = bank_shape(q, 0.32, 3.0)
        self.assertAlmostEqual(shaped.sum(), 0.0, places=10)
        self.assertLess(shaped[-50], 0.0)
        self.assertGreater(shaped[50], 0.0)

    def test_request_order(self):
        w = Valley()
        x = np.arange(61800, 62200)[None, :]
        y = np.arange(62700, 63300)[:, None]
        z = np.full((y.size, x.size), 7.0)
        r = w.reaches
        b = r.carve(x[:, 70:300], y[20:530, :], z[20:530, 70:300], epoch=8)
        r.carve(x, y, z, epoch=3)
        a = r.carve(x, y, z, epoch=8)
        self.assertTrue(np.isfinite(a[1]).any())
        for s, t in zip(a, b):
            np.testing.assert_array_equal(s[20:530, 70:300], t)
        # One-dimensional cross sections use the same positions and epochs.
        profile = r.carve(x[0], np.full(x.size, y[100, 0]), z[100], epoch=8)
        np.testing.assert_array_equal(profile[0], a[0][100])

    def test_flood_sequence(self):
        w = Valley()

        def last(width):
            for result in series(w, width, 32, center=(62080, 63040), stop=3):
                pass
            rec, (_, _, _, state), sl, view = result
            self.assertLess(rec["max_water_error_m"], 1e-10)
            self.assertLess(rec["max_solid_error_m"], 1e-10)
            return {k: v[sl] for k, v in state.items()}

        a = last(1536)
        b = last(768)
        for k in a:
            np.testing.assert_array_equal(a[k][12:-12, 12:-12], b[k])
