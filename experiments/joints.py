"""One world-space frame for inherited fracture planes and inclined bedding."""

from functools import lru_cache
import numpy as np
from refine import draw


@lru_cache(maxsize=32)
def frame(seed):
    t = draw(seed, "dip", 0, 0) * np.pi
    c, s = np.cos(t), np.sin(t)
    transform = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return (
        np.array([[1.0, 0.34, 0.12], [-0.16, 1.0, -0.095], [-0.13, -0.035, 1.0]])
        @ transform
    )


PITCH = (10.0, 8.0, 6.0)


def plane(i, axis, seed):
    # Shared parent planes retain their position when split into four children.
    return PITCH[axis] * (i + 0.165 * np.sin(i * 2.174 + seed % 7919 + 2.7 * axis))


def coords(seed, x, y, z):
    return tuple(a * x + b * y + c * z for a, b, c in frame(seed))


def damage(seed, uv, level):
    """Approximate normalised weakness within a scale-dependent damage zone."""
    out = 0.0
    for k, u in enumerate(uv[:2]):
        pitch = PITCH[k]
        i = np.rint(u / (pitch * level)) * level
        center = plane(i, k, seed)
        if level < 1:
            # Divide the actual irregular parent interval, including both ends.
            j = np.floor(u / pitch)
            j = np.where(plane(j, k, seed) > u, j - 1, j)
            j = np.where(plane(j + 1, k, seed) <= u, j + 1, j)
            start = plane(j, k, seed)
            span = plane(j + 1, k, seed) - start
            center = start + np.rint((u - start) / (span * level)) * span * level
        d = (u - center) / (0.064 * pitch * level)
        out = np.maximum(out, np.exp(-d * d))
    return out
