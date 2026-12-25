"""Simultaneous downhill transfers on equal-area cells. Depths in metres."""

import numpy as np


def faces(y, x):
    def span(d):
        return slice(max(0, -d), -d if d > 0 else None)

    return (span(y), span(x)), (span(-y), span(-x))


def gravity(z, stock, rock, saturation, h, level=0.0, passes=3):
    """Update elevation and mobile stock in place. Return cumulative gross depths."""
    initial = z.sum()
    loose = stock.sum()
    falls, slides, creep, received = [np.zeros_like(z) for _ in range(4)]
    directions = [
        (*faces(y, x), h * np.hypot(y, x))
        for y in (-1, 0, 1)
        for x in (-1, 0, 1)
        if x or y
    ]
    # Effective grid-scale thresholds, not angles of individual rock faces.
    failure = np.clip(0.43 - 0.14 * (rock - 1) - 0.10 * saturation, 0.21, 0.56)
    friction = np.clip(0.33 - 0.21 * saturation, 0.12, 0.33)
    for _ in range(passes):
        exposed = z > level
        bare = exposed * np.exp(-stock / 8)
        gain = np.zeros_like(z)
        broken = np.zeros_like(z)
        sliding = np.zeros_like(z)
        slow = np.zeros_like(z)
        for src, dst, distance in directions:
            drop = np.maximum(0, z[src] - z[dst])
            # Each of eight faces can spend at most one eighth of each budget.
            rubble = (
                bare[src]
                * np.minimum(
                    h * 0.012, np.maximum(0, drop - distance * failure[src]) * 0.36
                )
                / 8
            )
            available = stock[src] * exposed[src] / 8
            slip = np.minimum(
                available, np.maximum(0, drop - distance * friction[src]) * 0.55 / 8
            )
            drift = np.minimum(
                available - slip, drop * (0.006 + 0.012 * saturation[src]) / 8
            )
            broken[src] += rubble
            sliding[src] += slip
            slow[src] += drift
            gain[dst] += rubble + slip + drift
        stock += gain - sliding - slow
        z += gain - broken - sliding - slow
        falls += broken
        slides += sliding
        creep += slow
        received += gain
        assert stock.min() >= -1e-8
        np.maximum(stock, 0, out=stock)
    assert abs(z.sum() - initial) < 1e-4
    assert np.isclose(stock.sum(), loose + falls.sum(), rtol=1e-11, atol=1e-7)
    return falls, slides, creep, received
