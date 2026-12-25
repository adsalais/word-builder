"""Fixed nested display meshes with shared edge midpoints on a 10 cm lattice."""

import numpy as np

# Every step and radius is in 10 cm intervals. The inner 25 m always fit
# inside the finest ring with an additional guard band on the walking preset.
RINGS = ((8, 512), (4, 448), (2, 352), (1, 288))
N = 1025


def triangles(rows, cols, stride, flags, n):
    """Split only the triangle carrying the midpoint of the fine neighbour."""
    a = rows * n + cols
    b, c = a + stride, a + stride * n
    d = c + stride
    # flags: southern/eastern/northern/western edge against a finer square.
    # Convex nested square rings never require two splits in a single cell.
    base = np.stack([a, b, d, a, d, c], axis=-1).reshape(-1, 2, 3)
    extra = []
    for f, triangle, edge in ((1, 0, 0), (2, 0, 1), (4, 1, 1), (8, 1, 2)):
        where = flags == f
        if not where.any():
            continue
        p, q, r = np.roll(base[where, triangle], -edge, axis=1).T
        m = (p + q) // 2
        base[where, triangle] = np.stack([p, m, r], axis=1)
        extra.append(np.stack([m, q, r], axis=1))
    return np.concatenate([base.reshape(-1, 3), *extra]).astype(np.uint32)


def ring(step, radius, inner, n=N):
    center = n // 2
    if radius > center or radius % step or inner % step or not 0 <= inner < radius:
        raise ValueError("unaligned ring")
    u = np.arange(-radius, radius, step)
    x, y = np.meshgrid(u, u)
    keep = (x < -inner) | (x >= inner) | (y < -inner) | (y >= inner)
    x, y = x[keep], y[keep]
    flags = np.zeros_like(x)
    if inner:
        horizontal = (x >= -inner) & (x < inner)
        vertical = (y >= -inner) & (y < inner)
        flags[horizontal & (y == inner)] = 1
        flags[vertical & (x + step == -inner)] = 2
        flags[horizontal & (y + step == -inner)] = 4
        flags[vertical & (x == inner)] = 8
    return triangles(y + center, x + center, step, flags, n)


def layout(stage):
    if not 0 <= stage < len(RINGS):
        raise ValueError("invalid level")
    return [
        (s, r, RINGS[i + 1][1] if i < stage else 0)
        for i, (s, r) in enumerate(RINGS[: stage + 1])
    ]


def mesh(stage):
    return np.concatenate([ring(*a) for a in layout(stage)])


def parents(ids, stage):
    """Previous edge endpoints. Odd/odd lies on the SW to NE diagonal."""
    step, radius = RINGS[stage]
    row, col = np.divmod(np.asarray(ids, dtype=np.int64), N)
    active = (np.maximum(abs(row - 512), abs(col - 512)) <= radius) & (stage > 0)
    offset = active * step * ((row // step % 2) * N + col // step % 2)
    return ids - offset, ids + offset


def position(z, ids, stage, t):
    flat = z.ravel()
    left, right = parents(ids, stage)
    coarse = (flat[left] + flat[right]) * 0.5
    return (1 - t) * coarse + t * flat[ids]


def validate(stage, faces):
    """Verify projected winding, oriented interior incidence and perimeter."""
    p = faces.astype(np.int64)
    y, x = np.divmod(p, N)
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (
        y[:, 1] - y[:, 0]
    )
    assert np.all(area > 0) and area.sum() == 2 * (N - 1) ** 2
    start = p.ravel()
    end = np.roll(p, -1, axis=1).ravel()
    step = RINGS[0][0]
    axis = np.arange(0, N - 1, step)
    border = np.concatenate(
        [axis, axis * N + N - 1, N * N - 1 - axis, N * (N - 1 - axis)]
    )
    start = np.r_[start, np.roll(border, -1)]
    end = np.r_[end, border]
    forward = start < end

    def keys(a, b):
        return np.sort(a * N * N + b)

    oriented = keys(start[forward], end[forward])
    assert np.all(np.diff(oriented) > 0)
    assert np.array_equal(oriented, keys(end[~forward], start[~forward]))
    return dict(
        level=stage,
        triangles=len(faces),
        vertices=len(np.unique(faces)),
        open_interior=0,
        area_m2=float(area.sum() / 200),
    )


def collision(z, x, y):
    """Height in a fixed scene, using full detail at all display stages."""
    if min(x, y) < 0 or max(x, y) > (len(z) - 1) * 0.1:
        raise ValueError("outside scene")
    u, v = x * 10, y * 10
    i, j = min(int(v), len(z) - 2), min(int(u), len(z) - 2)
    u, v = u - j, v - i
    return (
        z[i, j] * (1 - max(u, v))
        + z[i + 1, j + 1] * min(u, v)
        + z[i + 1, j] * max(0, v - u)
        + z[i, j + 1] * max(0, u - v)
    )
