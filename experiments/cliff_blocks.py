"""Attached cliff solids clipped by inherited joint and bedding planes."""

import numpy as np
from joints import frame, PITCH, plane


def cells(seed, origin):
    """Enumerate cells by global ids. Compute centres before changing datum."""
    m = frame(seed)
    size = 52 * abs(m).sum(1)
    mid = m @ origin
    axes = [
        np.arange(int(np.floor((q - r) / p)) - 1, int(np.ceil((q + r) / p)) + 1)
        for q, r, p in zip(mid, size, PITCH)
    ]
    keys = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    low = np.column_stack([plane(keys[:, k], k, seed) for k in range(3)])
    high = np.column_stack([plane(keys[:, k] + 1, k, seed) for k in range(3)])
    centers = ((low + high) * 0.5) @ np.linalg.inv(m).T
    keep = np.max(abs(centers - origin), axis=1) < 44
    return zip(keys[keep], centers[keep], ((high - low) * 0.5)[keep])


def gap(index, axis):
    if axis == 2:
        return 0.035 if index % 4 else 0.11
    return 0.44 if index % 16 == 0 else 0.235 if index % 4 == 0 else 0.085


def terrain_height(z, xy):
    """Sample the contact mesh using its SW–NE diagonal."""
    u, v = (xy * 10 + np.array(z.shape[::-1]) // 2).T
    i, j = np.floor([u, v]).astype(int)
    a, b = u - i, v - j
    return (
        z[j, i] * (1 - np.maximum(a, b))
        + z[j + 1, i + 1] * np.minimum(a, b)
        + z[j, i + 1] * np.maximum(0, a - b)
        + z[j + 1, i] * np.maximum(0, b - a)
    )


def blocks(a, center_mm, datum, seed):
    from fractures import solid

    z = a["z"]
    if min(z.shape) < 161:
        return
    origin = np.r_[center_mm * 0.001, datum]
    m = frame(seed)
    ny, nx = z.shape
    # PERF (Rust): reject buried cells against a min/max height pyramid before
    # sampling. Use plane clipping in place of enumerating all plane triplets.
    for key, world, half in cells(seed, origin):
        center = world - origin
        dx, dy = np.rint(world[:2] * 10).astype(int) - center_mm // 100
        i, j = nx // 2 + dx, ny // 2 + dy
        if not (65 <= i < nx - 65 and 65 <= j < ny - 65):
            continue
        region = z[j - 60 : j + 61 : 10, i - 60 : i + 61 : 10]
        if region.max() < world[2] - 4 or region.min() > world[2] + 5:
            continue
        # Find a nearby contour crossing instead of extrapolating a vertical
        # wall from the slope at a potentially flat crest or foot.
        y, x = np.ogrid[-6:7, -6:7]
        p, q = np.unravel_index(
            np.argmin(abs(region - world[2]) + 0.19 * (x * x + y * y)), region.shape
        )
        row, col = j + 10 * (p - 6), i + 10 * (q - 6)
        if min(row, col, ny - row - 1, nx - col - 1) < 28:
            continue
        sx = (z[row, col + 28] - z[row, col - 28]) / 5.6
        sy = (z[row + 28, col] - z[row - 28, col]) / 5.6
        grade = np.hypot(sx, sy)
        if (
            grade < 0.92
            or a["ice"][row, col] > 8
            or a["water"][row, col] >= z[row, col]
        ):
            continue
        normal = np.array([-sx, -sy, 0.0]) / grade
        tangent = np.array([-normal[1], normal[0], 0.0])
        anchor = (
            np.r_[(col - nx // 2) * 0.1, (row - ny // 2) * 0.1, z[row, col] - datum]
            - center
        )
        offset = normal @ anchor + anchor[2] / grade
        rng = np.random.default_rng([int(seed), 708, *(int(k) % 2**32 for k in key)])
        hard = a["resistance"][row, col]
        strength = 0.25 + 0.75 * hard
        opening = rng.uniform(0.045, 0.15)
        planes = []
        for axis, n in enumerate(m):
            for side in (-1, 1):
                margin = gap(key[axis] + int(side > 0), axis) + opening
                planes.append([*(side * n), half[axis] - margin])
        # A retreating seam leaves caprock protruding past the weakened foot.
        toe = rng.uniform(0.45, 1.55)
        reach = toe + strength * rng.uniform(1.7, 4.2)
        lean = rng.uniform(-0.24, 0.15)
        front = normal + lean * tangent
        planes.extend(
            [
                [*front[:2], -0.2 * strength, offset + reach],
                [*normal[:2], -0.91, offset + reach + 1.5],
                [*normal[:2], 0.54, offset + reach + 1.35],
            ]
        )
        for side in (-1, 1):
            bevel = normal + side * rng.uniform(0.42, 0.85) * tangent
            planes.append(
                [
                    *bevel[:2],
                    rng.uniform(-0.25, 0.25),
                    offset + reach + rng.uniform(0.65, 2.1),
                ]
            )
        # Open the back of a slab at the top, retaining a buried lower hinge.
        split = rng.random() < 0.42
        if split:
            planes.append([*(-normal[:2]), 0.57, -offset + 0.86])

        # Select a child plane in the inherited cell. Bevel the two lips
        # independently. Reject the refinement if either half loses contact.
        def attached(bounds):
            part = solid(bounds)
            if not part.size:
                return None
            tri = part + center
            if np.max(abs(tri)) >= 51.1:
                return None
            verts = tri.reshape(-1, 3)
            if np.any(abs(verts[:, :2]) * 10 >= np.array([nx // 2 - 1, ny // 2 - 1])):
                return None
            depth = verts[:, 2] + datum - terrain_height(z, verts[:, :2])
            if depth.min() > -0.42 or depth.max() < 1.0:
                return None
            return tri

        base = attached(planes)
        if base is None:
            continue
        if rng.random() < 0.54 + 0.35 * a["fracture"][row, col]:
            axis = int(np.argmax(abs(m[:2] @ tangent)))
            shift = half[axis] * rng.choice([-0.5, 0.0, 0.0, 0.5])
            children = []
            for side in (-1, 1):
                n = side * m[axis]
                lip = n + 0.64 * normal
                child = attached(
                    planes
                    + [
                        [*n, side * shift - 0.055],
                        [
                            *lip,
                            side * shift
                            + 0.64 * (offset + reach)
                            - rng.uniform(0.14, 0.81),
                        ],
                    ]
                )
                if child is None:
                    break
                children.append(child)
            if len(children) == 2:
                for idx, child in enumerate(children):
                    yield (*key, idx), child, split
                continue
        yield (*key, -1), base, split
