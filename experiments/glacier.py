"""Experimental moving ice and abrasion. Model lengths in meters."""

import numpy as np


def shift(a, y, x):
    b = np.roll(a, (y, x), (0, 1))
    if y:
        b[0 if y > 0 else -1, :] = 0
    if x:
        b[:, 0 if x > 0 else -1] = 0
    return b


class Ice:
    def __init__(self, shape, h, temperature=None):
        self.h = h
        self.temp = temperature
        self.ice = np.zeros(shape)
        self.debris = np.zeros(shape)
        self.peak = np.zeros(shape)
        self.wear = np.zeros(shape)
        self.delivered = np.zeros(shape)
        self.ledger = np.zeros(4)

    def step(self, epoch, dt, z, dry, runoff, loose, layer):
        # Water-equivalent ice. Use only a fraction of available runoff.
        t = self.temp if self.temp is not None else (3 if epoch <= 5 else 18)
        temp = t - 0.0065 * np.maximum(0, z)
        snow = runoff * dt * np.clip((1 - temp) / 3, 0, 1) * dry
        start = self.ice.sum()
        self.ice += snow
        melt = np.where(
            dry, np.minimum(self.ice, 0.65 * dt * np.maximum(temp, 0)), self.ice
        )
        self.ice -= melt
        # Simultaneous downhill flux on the ice surface. Closed outer edges.
        surface = z + self.ice
        neighbors = []
        total = np.zeros_like(z)
        side = np.zeros_like(z)
        for y in (-1, 0, 1):
            for x in (-1, 0, 1):
                if not (x or y):
                    continue
                dist = self.h * np.hypot(y, x)
                valid = shift(np.ones_like(dry), -y, -x)
                slope = valid * np.maximum(0, surface - shift(surface, -y, -x)) / dist
                weight = slope**2
                neighbors.append((y, x, weight))
                total += weight
                # A higher flank in contact with moving ice is scoured toward
                # the lower bed. Do not prescribe a final cross-section.
                relief = np.maximum(0, z - shift(z, -y, -x))
                contact = np.clip((shift(self.ice, -y, -x) - relief) / 40, 0, 1)
                side = np.maximum(side, contact * relief / dist * valid)
        speed = np.minimum(1, np.sqrt(total) * 6)
        share = (
            np.minimum(0.75, dt * 15 / self.h) * speed * np.clip(self.ice / 40, 0, 1)
        )
        mobility = speed * np.clip(self.ice / 70, 0, 1)
        removal = dt * np.minimum(0.06, 0.012 * mobility + 0.17 * side)
        removal = np.minimum(removal, 0.01 * self.h) * dry
        lift = np.minimum(loose, removal)
        cut = np.minimum(layer, removal - lift)
        self.debris += lift + cut
        self.wear += lift + cut
        self.peak = np.maximum(self.peak, self.ice)
        # Limit total donor flux to a fraction of summed downhill drops.
        # Repartition below by drop so each face spends <= drop/16.
        drops = [np.sqrt(w) * self.h * np.hypot(y, x) for y, x, w in neighbors]
        relief_sum = sum(drops)
        moving = np.minimum(self.ice * share, relief_sum / 16)
        share = np.divide(moving, self.ice, where=self.ice > 0, out=np.zeros_like(z))
        carried = self.debris * share
        self.ice -= moving
        self.debris -= carried
        for (y, x, _), drop in zip(neighbors, drops):
            fraction = np.divide(
                drop, relief_sum, where=relief_sum > 0, out=np.zeros_like(z)
            )
            self.ice += shift(moving * fraction, y, x)
            self.debris += shift(carried * fraction, y, x)
        # Calving and melt in water leave the land water ledger.
        calved = self.ice[~dry].sum() + melt[~dry].sum()
        self.ice[~dry] = 0
        release = np.minimum(self.debris, 0.02 * self.h * dt / 25) * np.clip(
            1 - self.ice / 30, 0, 1
        )
        self.debris -= release
        self.delivered += release
        self.ledger += [snow.sum(), melt[dry].sum(), calved, self.ice.sum() - start]
        assert np.isclose(
            start + snow.sum(), self.ice.sum() + melt[dry].sum() + calved, atol=1e-7
        )
        assert np.isclose(
            self.wear.sum(), self.debris.sum() + self.delivered.sum(), atol=1e-7
        )
        assert self.ice.min() >= 0 and self.debris.min() >= 0
        return np.maximum(0, runoff + (melt * dry - snow) / dt), lift, cut, release
