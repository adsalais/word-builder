"""Static sub-metre relief. A single-valued envelope keeps contact and display aligned."""

import numpy as np


def blocks(x, y, seed, size, coverage):
    """Jittered fractured blocks. Sample all potential owners, even outside a patch."""
    # Hash integer patch coordinates, never a request-local RNG stream.
    ix = np.floor(x / size).astype(np.int64)
    iy = np.floor(y / size).astype(np.int64)
    X, idx = np.unique(ix, return_inverse=True)
    Y, idy = np.unique(iy, return_inverse=True)
    index = idy.reshape(-1, 1), idx.reshape(1, -1)
    result = np.zeros((y.size, x.size))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            a = (X[None, :] + dx).astype(np.uint64)
            b = (Y[:, None] + dy).astype(np.uint64)
            key = (
                (a * np.uint64(0x9E3779B97F4A7C15))
                ^ (b * np.uint64(0x94D049BB133111EB))
                ^ np.uint64(seed)
            )

            def value(k):
                h = key + np.uint64(k * 0x85EBCA6B)
                h = (h ^ (h >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
                h = (h ^ (h >> 27)) * np.uint64(0x94D049BB133111EB)
                return ((h ^ (h >> 31)) >> 11) * (1 / 2**53)

            hit = value(1) < coverage
            if not hit.any():
                continue
            u = x / size - (ix + dx + 0.08 + 0.84 * value(2)[index])
            v = y / size - (iy + dy + 0.08 + 0.84 * value(3)[index])
            angle = value(4) * np.pi
            c, s = np.cos(angle)[index], np.sin(angle)[index]
            radius = (0.12 + 0.35 * value(5) ** 2)[index]
            p = (u * c + v * s) / radius
            q = (v * c - u * s) / (radius * (0.54 + 0.42 * value(6)[index]))
            # Independent joints and a tilted cap. The footprint stays within
            # one owner cell of the centre even at its furthest corner.
            side = np.maximum.reduce(
                [abs(p), abs(q), abs(0.78 * p + 0.71 * q), abs(0.62 * p - 0.83 * q)]
            )
            shape = np.minimum(
                2.6 * (1 - side), 0.86 + 0.25 * p - 0.18 * q - 0.18 * abs(p + 0.6 * q)
            )
            top = (
                hit[index]
                * np.maximum(shape, 0)
                * radius
                * size
                * (0.62 + 0.9 * value(7)[index])
            )
            np.maximum(result, top, out=result)
    return result


def near_field(
    x, y, z, seed, spacing, activity, cover, fall, debris, joint, hard, warp, patch
):
    """Return displacement, detached clast thickness, exposed ledge weight."""
    bed = np.exp(-cover / 3)
    supply = 1 - np.exp(-(fall + 0.7 * debris) / 95)
    mask = activity * min(1.0, (800 - spacing) / 400)
    # Terrace the bed around discontinuous inclined contacts. Warping depends
    # only on world-space bands, so gradients are independent of job bounds.
    phase = z - 0.16 * x + 0.11 * y + 1.05 * warp + 0.46 * patch
    p = phase / 1.76
    bench = 0.21 * np.tanh(3.7 * np.sin(2 * np.pi * p))
    exposure = bed * (0.28 + 0.72 * hard) * np.clip(0.62 + warp + 0.4 * patch, 0, 1)
    ledge = exposure * bench
    scars = joint * np.maximum(0, 0.3 - patch) * 0.19
    # Large intact fragments and two breakdown sizes, reinforced at joints.
    loose = np.clip(0.53 + 0.4 * joint + 0.34 * patch - 0.19 * warp, 0.13, 1)
    rock = (
        blocks(x, y, seed + 310, 4.7, 0.32)
        * (0.35 + 0.65 * bed)
        * (0.46 + 0.54 * loose)
    )
    if spacing < 400:
        rock += (
            blocks(x, y, seed + 311, 1.35, 0.52)
            * loose
            * min(1.0, (400 - spacing) / 200)
        )
    if spacing < 200:
        rock += blocks(x, y, seed + 312, 0.46, 0.74) * loose * ((200 - spacing) / 100)
    rock *= mask * (0.13 + 0.87 * supply)
    return mask * (ledge - scars) + rock, rock, exposure * mask
