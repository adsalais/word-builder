"""Smooth atlas reconstruction and glacial bedforms in world coordinates."""

import numpy as np


def surface(a, x, y):
    """Tensor Hermite joins near atlas nodes, linear between the joins.

    Limit the common tangent to the smaller adjacent slope. Work on rectangular
    axes and only fetch the required atlas rows. No patch-relative gradients.
    """

    def axis(q, n):
        v = np.clip(np.ravel(q), 0, n - 1)
        i = np.minimum(v.astype(int), n - 2)
        return np.clip(i + np.arange(-1, 3)[:, None], 0, n - 1), v - i

    def blend(p, t):
        a, b, c, d = p

        def common(left, right):
            return np.where(
                left * right > 0, np.sign(left) * np.minimum(abs(left), abs(right)), 0.0
            )

        def taper(u):
            return u * np.maximum(0, 1 - u / 0.08) ** 2

        slope = c - b
        return (
            b
            + t * slope
            + taper(t) * (common(b - a, slope) - slope)
            - taper(1 - t) * (common(slope, d - c) - slope)
        )

    rows, v = axis(y, len(a))
    cols, u = axis(x, a.shape[1])
    ids, inv = np.unique(rows, return_inverse=True)
    along = blend([a[ids[:, None], k] for k in cols], u)
    return blend([along[k].T for k in inv.reshape(rows.shape)], v).T


def bedforms(world, x, y, cut, cover, ice):
    """Elongated bedrock ribs and plucked lee steps beneath former ice."""
    from midrelief import field
    from refine import interpolate

    weight = np.clip((cut - 35) / 240, 0, 1) ** 1.5 * np.exp(-cover / 12 - ice / 18)
    if not weight.any():
        return np.zeros_like(cut)

    def height(dx, dy):
        return interpolate(
            world.data["z"], (x + dx) / world.h - 0.5, (y + dy) / world.h - 0.5
        )

    gx = height(-540, 0) - height(540, 0)
    gy = height(0, -540) - height(0, 540)
    norm = np.sqrt(gx * gx + gy * gy + 40**2)
    gx, gy = gx / norm, gy / norm
    # Cross-fade stationary oriented fields. Rotating world coordinates with
    # a spatially varying angle would shear the field far from the origin.
    seed = world.seed + 376
    warp = field(seed, x / 82, y / 82)
    rough = field(seed + 1, x / 21, y / 21)
    out = np.zeros_like(cut)
    total = np.zeros_like(cut)
    for k in range(4):
        t = k * np.pi / 4
        c, s = np.cos(t), np.sin(t)
        along = x * c + y * s
        across = y * c - x * s
        direction = gx * c + gy * s
        w = direction**8
        rib = field(seed + k + 2, along / 143 + 0.2 * warp, across / 35 + 0.34 * warp)
        # Glacial abrasion rounds the upstream slope. A sharp fall across a
        # joint represents plucking on the downstream side.
        phase = along / 103 + 0.19 * warp + 0.035 * rough
        ramp = np.arctan2(
            0.88 * np.sin(phase * 2 * np.pi), 1 + 0.88 * np.cos(phase * 2 * np.pi)
        )
        out += w * (17 * rib + direction * ramp * (5 + 4 * rib))
        total += w
    return weight * (out / (total + 0.07) + 1.3 * rough)
