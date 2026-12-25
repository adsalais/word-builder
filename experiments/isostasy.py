"""Regional flexural isostasy. Lengths in metres, times in years.

The crust bends over tens of kilometres, so the response is solved once on the
continental grid. Local windows sample the resulting motion in world space
and never solve their own. Two neighbouring regions therefore share one border.
"""

import numpy as np

MANTLE = 3300.0
ROCK = 2700.0 / MANTLE
WATER = 1000.0 / MANTLE  # The glacier model stores ice as water equivalent.
LENGTH = 35000.0  # Flexural parameter, elastic thickness near 20 km.
DELAY = 4000.0  # Mantle relaxation time.


class Flexure:
    """Thin elastic plate over a viscous mantle, unloaded beyond the map."""

    def __init__(self, shape, spacing, length=LENGTH, delay=DELAY):
        if (
            not np.isfinite([spacing, length, delay]).all()
            or min(spacing, length, delay) <= 0
        ):
            raise ValueError("invalid flexure")
        self.shape = shape
        self.delay = delay
        # Six flexural parameters isolate opposite coasts in the periodic transform.
        self.pad = int(np.ceil(6 * length / spacing))
        self.size = tuple(n + 2 * self.pad for n in shape)
        ky = 2 * np.pi * np.fft.fftfreq(self.size[0], spacing)[:, None]
        kx = 2 * np.pi * np.fft.rfftfreq(self.size[1], spacing)[None, :]
        self.transfer = 1 / (1 + length**4 * (kx * kx + ky * ky) ** 2)

    def equilibrium(self, load):
        """Vertical motion balancing a load in metres of mantle equivalent."""
        if np.shape(load) != self.shape:
            raise ValueError("load does not match the grid")
        # PERF (Rust) Reuse transform buffers.
        w = np.fft.irfft2(
            np.fft.rfft2(np.pad(load, self.pad)) * self.transfer, s=self.size
        )
        p = self.pad
        return -w[p : p + self.shape[0], p : p + self.shape[1]]

    def change(self, previous, load, dt):
        """Motion during dt, relaxing exponentially towards equilibrium."""
        return -np.expm1(-dt / self.delay) * (self.equilibrium(load) - previous)
