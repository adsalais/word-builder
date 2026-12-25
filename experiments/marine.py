"""Conservative marine settling on the evolving regional elevation grid.

All stock arrays here are equivalent thicknesses on equal-area cells.
Only the unresolved offshore fraction leaves the modeled system.
"""

import numpy as np


def neighbors(a):
    """Eight-neighbor sum, open array edges with no wrapping."""
    pad = np.pad(a, 1)
    n, m = a.shape
    return sum(
        pad[y : y + n, x : x + m]
        for y in range(3)
        for x in range(3)
        if (x, y) != (1, 1)
    )


def connected(wet):
    reached = np.zeros_like(wet)
    reached[[0, -1]] = wet[[0, -1]]
    reached[:, [0, -1]] = wet[:, [0, -1]]
    for _ in range(wet.size):
        grown = reached | (wet & (neighbors(reached.astype(np.int8)) > 0))
        if np.array_equal(grown, reached):
            return reached
        reached = grown
    raise AssertionError("ocean flood failed")


def deposit(rock, stock, sea, protected, river, slide, wear, exposure, limit, dt):
    """Commit a single step in place. Return diagnostics for the solids ledger."""
    assert not np.any((river + slide)[~sea]) and not np.any(protected & ~sea)
    assert np.all((exposure >= 0) & (exposure <= 1 + 1e-12))
    h = rock + stock
    before = stock.sum()
    # Debris from worn coastal rock enters adjacent sea cells exactly once.
    count = neighbors(sea.astype(np.int8))
    assert not np.any(wear[count == 0])
    debris = sea * neighbors(wear / np.maximum(count, 1))
    supply = river + slide + debris
    assert np.isclose(supply.sum(), river.sum() + slide.sum() + wear.sum())
    # Fetch-weighted reworking diminishes with water depth.
    depth = np.maximum(0, -h)
    scour = (
        np.minimum(
            stock * (1 - np.exp(-0.025 * dt * exposure * np.exp(-depth / 12))), limit
        )
        * sea
    )
    stock -= scour
    load = supply + scour
    # Keep an open boundary and active major mouths. Existing shallow
    # water there may receive material only up to the submerged ceiling.
    ceiling = np.where(protected, -0.30, 0.65)
    room = sea * np.maximum(0, np.minimum(limit, ceiling - rock - stock))
    room[[0, -1]] = 0
    room[:, [0, -1]] = 0
    settled = np.zeros_like(stock)
    # Equal-area D8 transport, weighted toward shallow water.
    weight = sea * (0.15 + 0.85 * np.exp(-depth / 35))
    denom = neighbors(weight)
    trap = (0.22 + 0.43 * np.exp(-depth / 20)) * (1 - 0.65 * exposure)
    for step in range(6):
        amount = np.minimum(room - settled, load * (trap if step < 5 else 1.0))
        settled += amount
        load -= amount
        if step != 5:
            shares = np.divide(load, denom, out=np.zeros_like(load), where=denom > 0)
            load = weight * neighbors(shares) + np.where(denom > 0, 0, load)
    # A new bar must not dam a surviving marine cell. Lower candidate
    # sills to sea level if they would sever the ocean connection.
    emerged = sea & (rock + stock + settled > 0)
    if emerged.any():
        wet = sea & ~emerged
        isolated = wet & ~connected(wet)
        if isolated.any():
            # Conservative fallback for ambiguous simultaneous closures.
            # Restore just the new dry components touching disconnected water.
            undo = emerged & (neighbors(isolated.astype(np.int8)) > 0)
            while True:
                more = emerged & (neighbors(undo.astype(np.int8)) > 0) & ~undo
                if not more.any():
                    break
                undo |= more
            load[undo] += settled[undo]
            settled[undo] = 0
            wet = sea & (rock + stock + settled <= 0)
            assert np.array_equal(connected(wet), wet)
    stock += settled
    assert stock.min() >= -1e-9 and load.min() >= -1e-9
    assert np.all((rock + stock)[protected] <= 1e-9)
    assert abs(before + supply.sum() - stock.sum() - load.sum()) < 1e-7
    return settled, scour, load.sum()
