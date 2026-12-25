"""Reduced elastic plate experiment. Spatial frequencies in rad/m, time in epochs."""

import numpy as np


# Largest permanent uplift by thrusting, in metres. Elastic folds add to it.
THICKENING = 350.0
# Largest elastic arch and trough. Folds texture a range, they do not build it.
ARCH = 450.0
TROUGH = 150.0


class Folding:
    def __init__(self, h, normal, rock, mask):
        self.shape = rock.shape
        self.xx = normal[..., 0] ** 2
        self.xy = normal[..., 0] * normal[..., 1]
        self.yy = normal[..., 1] ** 2
        self.mask = mask
        self.weakness = np.clip(0.78 + 1.35 * (rock - 1), 0.15, 1.65)
        self.stress = np.zeros((3, *rock.shape))
        self.w = np.zeros_like(rock)
        self.plastic = np.zeros_like(rock)
        self.yield_height = 0.4 * (410 - 155 * self.weakness)
        # Pad source tensors to isolate opposite coasts. The visible domain
        # also has 32 exterior cells where the vertical displacement is zero.
        n, m = rock.shape
        pad = 2 * int(np.ceil(120000 / h / 16)) * 16
        self.size = n + pad, m + pad
        k = 2 * np.pi * np.fft.rfftfreq(self.size[1], h)
        ky = 2 * np.pi * np.fft.fftfreq(self.size[0], h)
        self.kernel = np.exp(-0.5 * 85000**2 * (k[None, :] ** 2 + ky[:, None] ** 2))
        u = 2 * np.pi * np.fft.rfftfreq(m, h)[None, :] * 5450
        v = 2 * np.pi * np.fft.fftfreq(n, h)[:, None] * 5450
        self.curvature = (u * u, 2 * u * v, v * v)
        self.k2 = u * u + v * v
        self.bending = 1 / (1 + 0.62 * self.k2**2)
        self.flexible = 1 / (1 + 0.19 * self.k2**2)

    def advance(self, load, z):
        n, m = z.shape
        bending = np.zeros_like(z)
        # Compression acts on the curvature of the deformed plate, with
        # a small contribution from surface loading and erosion.
        top = np.fft.rfft2(self.w + 0.22 * z)
        for stress, direction, k in zip(
            self.stress, (self.xx, self.xy, self.yy), self.curvature
        ):
            source = np.fft.rfft2(load * direction, s=self.size)
            stress *= 0.91
            stress += 0.09 * np.fft.irfft2(source * self.kernel, s=self.size)[:n, :m]
            bending += stress * np.fft.irfft2(top * k, s=self.shape)
        pressure = np.maximum(0, self.stress[0] + self.stress[2])
        driving = ARCH * np.tanh(
            0.55 * bending * self.weakness / (0.6 + pressure) / ARCH
        )
        # Implicit fourth-order bending, buoyant restoration, bounded strain.
        rhs = np.fft.rfft2(0.94 * self.w + driving)
        stiff = np.fft.irfft2(rhs * self.bending, s=self.shape)
        soft = np.fft.irfft2(rhs * self.flexible, s=self.shape)
        trial = stiff + (soft - stiff) * self.weakness / 1.65
        # Compression also thickens the crust. Yield preferentially by
        # thrusting when downward flexure is resisted by buoyancy.
        limit = np.where(trial < 0, TROUGH, ARCH)
        trial = limit * np.tanh(trial / limit)
        change = 30 * np.tanh((trial - self.w) / 30) * self.mask
        # Elastic-plastic split. When compression pushes an anticline
        # past yield, part of its shortening becomes permanent. Transfer
        # displacement between reservoirs without double-counting uplift.
        self.w += change
        transfer = (
            0.32
            * np.maximum(0, self.w - self.yield_height)
            * pressure
            / (0.5 + pressure)
        )
        # Stacked thrusts harden. Each metre leaves less room for the next.
        transfer *= np.maximum(0, 1 - self.plastic / THICKENING)
        self.plastic += transfer
        self.w -= transfer
        return change
