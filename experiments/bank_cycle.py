"""Finite-volume bank columns on a fixed strip of each atlas reach."""

import numpy as np

# One hundred twenty-eight lateral intervals, from -2 to +2 original widths.
LATERAL = np.arange(-64, 65) / 32


def resistance(base, fine, gravel, exposed):
    """Dimensionless effective hardness. Exposed substrate hardens, fines loosen."""
    cover = fine + gravel
    shield = -np.expm1(-cover / 0.085)
    armor = gravel / np.maximum(cover, 1.0e-12)
    substrate = base + (0.96 - base) * 0.64 * (-np.expm1(-exposed / 0.35))
    return np.clip(substrate * (1 - shield) + shield * (0.075 + 0.84 * armor), 0.0, 1.0)


def bank_shape(q, bar, depth):
    return -bar * depth * 2.6 * q * np.maximum(0, 1 - q * q)


class BankCycle:
    def __init__(self, base, hard, fines=None):
        self.width = base[:, 2, None]
        self.depth = base[:, 3, None]
        self.hard = hard[:, None]
        self.yield_fine = 0.74 - 0.48 * self.hard if fines is None else fines[:, None]
        length = np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1)
        self.area = (
            (np.r_[0, length] + np.r_[length, 0])[:, None] * 0.5 * self.width / 32
        )
        self.z = self.target(np.zeros(len(base)), np.zeros(len(base)))
        self.initial = self.z.copy()
        self.fine = np.zeros_like(self.z)
        self.gravel = np.zeros_like(self.z)
        self.exposed = np.zeros_like(self.z)
        self.exported = 0.0
        self.imported = 0.0

    def target(self, offset, bar):
        q = 2 * (LATERAL - offset[:, None] / self.width)
        return -self.depth * np.maximum(0, 1 - q * q) + bank_shape(
            q, bar[:, None], self.depth
        )

    def material(self, offset, sign, mode=True):
        """Read both sides of the active section before moving its banks."""
        x = LATERAL - offset[:, None] / self.width
        f, g = (0.0, 0.0) if mode == "exposure" else (self.fine, self.gravel)
        hard = resistance(self.hard, f, g, 0.0 if mode == "deposits" else self.exposed)

        def band(center):
            weights = np.exp(-(((x - center) / 0.13) ** 2))
            return ((hard - self.hard) * weights).sum(axis=1) / weights.sum(axis=1)

        # Toe erosion and the roughness of the facing bar both affect mobility.
        return 0.72 * band(0.42 * sign[:, None]) + 0.28 * band(-0.38 * sign[:, None])

    def advance(self, offset, bar, intensity, inlet=(0.0, 0.0)):
        carry = np.asarray(inlet, dtype=float).copy()
        if carry.shape != (2,) or not np.isfinite(carry).all() or carry.min() < 0:
            raise ValueError("expected two nonnegative incoming volumes")
        self.imported += float(carry.sum())
        target = self.target(offset, bar)
        cut = np.maximum(self.z - target, 0)
        space = np.maximum(target - self.z, 0)
        # Re-entrain the surface mixture before recruiting new substrate.
        cover = self.fine + self.gravel
        fraction = np.minimum(1, cut / np.maximum(cover, 1.0e-15))
        fresh = np.maximum(0, cut - cover)
        removed_f = self.fine * fraction + fresh * self.yield_fine
        removed_g = cut - removed_f
        self.exposed += fresh
        self.fine *= 1 - fraction
        self.gravel *= 1 - fraction
        available = np.stack(
            ((removed_f * self.area).sum(1), (removed_g * self.area).sum(1)), axis=1
        )
        demand = (space * self.area).sum(1)
        deposits = np.zeros_like(available)
        transferred = 0.0
        # PERF (Rust): benchmark a sequential two-grain scan against batched
        # independent reaches. Preserve downstream order and nonnegative stores.
        retention = np.clip([0.85 - 0.12 * intensity, 0.99 - 0.035 * intensity], 0, 1)
        for i, local in enumerate(available):
            supply = local + carry
            settling = supply * retention
            deposits[i] = settling * min(1, demand[i] / max(settling.sum(), 1.0e-15))
            carry = supply - deposits[i]
            if i + 1 < len(available):
                transferred += float(carry.sum())
        add = deposits / np.maximum(demand[:, None], 1.0e-15)
        self.fine += space * add[:, 0, None]
        self.gravel += space * add[:, 1, None]
        self.z = self.initial - self.exposed + self.fine + self.gravel
        self.exported += float(carry.sum())
        error = float(
            ((self.z - self.initial) * self.area).sum() + self.exported - self.imported
        )
        if abs(error) > 1.0e-7 or (carry < -1.0e-10).any():
            raise ArithmeticError("bank sediment balance")
        fresh_f = (fresh * self.area * self.yield_fine).sum()
        return dict(
            input_m3=float(sum(inlet)),
            input_by_grain=list(map(float, inlet)),
            fresh_by_grain=[float(fresh_f), float((fresh * self.area).sum() - fresh_f)],
            stock_by_grain=[
                float((self.fine * self.area).sum()),
                float((self.gravel * self.area).sum()),
            ],
            export_by_grain=carry.tolist(),
            cut_m3=float(available.sum()),
            reworked_m3=float((cover * fraction * self.area).sum()),
            deposited_m3=float(deposits.sum()),
            fine_m3=float((self.fine * self.area).sum()),
            gravel_m3=float((self.gravel * self.area).sum()),
            export_m3=float(carry.sum()),
            fine_export_m3=float(carry[0]),
            gravel_export_m3=float(carry[1]),
            residual_m3=error,
            station_transit_m3=transferred,
        ), self.z - target
