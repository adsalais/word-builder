"""Kinematic reconstruction of historical beds. All spatial derivatives use metres."""

import numpy as np

VERSION = 1


class Motion:
    def __init__(self, shape):
        self.state = np.zeros((3, *shape))

    def advance(self, dz, plastic, h):
        # Integrate the signed change of inclination. Uniform uplift cancels.
        dy, dx = np.gradient(dz, h)
        self.state[0] += dx
        self.state[1] += dy
        # Permanent differential displacement records yielding, even after unloading.
        self.state[2] += np.hypot(*np.gradient(plastic, h))

    def snapshot(self, cell):
        return self.state.reshape(3, -1)[:, cell].copy()

    def encode(self, cell, birth):
        x, y, yielded = self.snapshot(cell) - birth
        norm = np.hypot(x, y)
        scale = 127 * np.tanh(norm / 0.04) / np.maximum(norm, 1e-15)
        slip = 127 * np.tanh(yielded / 0.02)
        return np.rint(np.stack([x * scale, y * scale, slip], axis=1)).astype("i1")


def load(src, a, ix):
    if "motion_version" not in src:
        return
    q = src["bed_motion"]
    if (
        int(src["motion_version"]) != VERSION
        or q.shape != (len(ix), 3)
        or q.dtype != np.int8
        or np.any(q[:, 2] < 0)
        or np.any(q == -128)
        or np.any(np.hypot(*q[:, :2].astype(float).T) > 128)
    ):
        raise ValueError("invalid historical bed motion")
    a["bed_motion"] = q[ix]
    # Depth of each contact relative to the retained stack at the donor.
    # An inclined reverse fault intersects older horizons farther from its axis.
    if ix.size:
        sums = np.cumsum(src["bed_height"][ix], dtype=np.float64)
        ids = src["bed_cell"][ix]
        above = sums[a["bed_offsets"][ids + 1] - 1] - sums
        a["bed_offset"] = 0.26 + 0.32 * np.tanh(
            1.7 * above / (0.32 * float(a.get("spacing", 4000)))
        )
    else:
        a["bed_offset"] = np.empty(0)


def thickness(grid, motion, x, y, interpolate):
    if motion is None:
        return interpolate(grid, x, y)
    # PERF (Rust) Reuse bilinear indices and weights for all epochs in a patch.
    codes, offset = motion
    j, i = x.astype(int), y.astype(int)
    a = x - j
    b = y - i

    def donor(u, v):
        row = np.minimum(i + v, len(grid) - 1)
        col = np.minimum(j + u, grid.shape[1] - 1)
        q = codes[row, col]
        sx, sy, slip = (q[..., k].astype(float) / 127 for k in range(3))
        strength = np.hypot(sx, sy)
        # Odd corrections to each symmetric tent integrate to zero. The
        # bound protects the order of the contacts without clipping heights.
        along = ((a - u) * sx + (b - v) * sy) / np.maximum(strength, 1e-12)
        bend = 0.33 * np.sin(np.pi * along) + 0.16 * along
        # A pair of opposing reverse offsets around a yielded hinge.
        fault = slip * 0.34 * np.sign(along) * (np.abs(along) > offset[row, col])
        return grid[row, col] * (1 - strength * (bend + fault))

    def line(v):
        return donor(0, v) * (1 - a) + donor(1, v) * a

    return line(0) * (1 - b) + line(1) * b
