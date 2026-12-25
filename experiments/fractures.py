"""Attached polyhedral rock volumes in metres relative to the patch datum."""

from itertools import combinations
import numpy as np
from refine import draw
from cliff_blocks import blocks as cliff_blocks


def solid(planes):
    """Intersect half spaces n.x <= d. Triangulate each outward-facing polygon."""
    p = np.asarray(planes, float)
    n, d = p[:, :3], p[:, 3]
    triples = np.array(list(combinations(range(len(p)), 3)))
    ids = triples[abs(np.linalg.det(n[triples])) > 1e-8]
    v = np.linalg.solve(n[ids], d[ids, None])[..., 0]
    v = np.unique(v[(v @ n.T <= d + 1e-9).all(axis=1)].round(10), axis=0)
    faces = []
    for axis, offset in zip(n, d):
        pts = v[abs(v @ axis - offset) < 1e-8]
        if len(pts) < 3:
            continue
        r = pts - pts.mean(axis=0)
        u = r[0]
        w = np.cross(axis / np.linalg.norm(axis), u)
        pts = pts[np.argsort(np.arctan2(r @ w, r @ u))]
        faces.extend([pts[0], a, b] for a, b in zip(pts[1:], pts[2:]))
    return np.asarray(faces)


def worn_cap(planes, wear, rng):
    """Clip exposed corners of a loose block without moving the joint plane."""
    original = solid(planes)
    if not original.size:
        return original
    points = original.reshape(-1, 3)
    extra = []
    # PERF (Rust): incremental convex clipping avoids another full triple solve.
    for i in range(7):
        az = (i + rng.uniform(-0.35, 0.35)) * 2 * np.pi / 7
        n = np.array([np.cos(az), np.sin(az), rng.uniform(0.43, 1.7)])
        support = (points @ n).max()
        retreat = (0.025 + 0.15 * wear) * rng.uniform(0.5, 1.18)
        extra.append([*n, support - retreat])
    return solid(planes + extra)


def volumes(
    a, center_mm, datum, seed, radius=None, stats=None, anchors=None, chip_radius=None
):
    """Own peaks by global 10 cm sample. Peak detection needs six halo samples. Include full runout and link ranges for secondary features."""
    c = a["clasts"]
    peaks = (c > 0.32) & (a["water"] <= a["z"])
    peaks[:6] = peaks[-6:] = False
    peaks[:, :6] = peaks[:, -6:] = False
    interior = np.s_[6:-6, 6:-6]
    for j in range(-6, 7):
        for i in range(-6, 7):
            if not 0 < i * i + j * j <= 36:
                continue
            other = c[6 + j : c.shape[0] - 6 + j, 6 + i : c.shape[1] - 6 + i]
            peaks[interior] &= (
                c[interior] > other if (j, i) < (0, 0) else c[interior] >= other
            )
    strike = draw(seed, "dip", 0, 0) * np.pi
    dip = np.array([0.13, 0.035])
    pieces = []
    chips = []
    owners = []
    for j, i in zip(*np.where(peaks)):
        xy = np.array([i - c.shape[1] // 2, j - c.shape[0] // 2])
        if radius is not None and abs(xy).max() > radius * 10:
            continue
        key = center_mm + 100 * xy
        rng = np.random.default_rng([int(seed), *(int(t) % 2**64 for t in key)])
        h = c[j, i]
        fracture = a["fracture"][j, i]
        hard = a["resistance"][j, i]
        if h >= 0.62 and "block" in a and "layer" in a:
            owners.append((j, i, h))
        angle = rng.uniform(-0.72, 0.72)
        t = strike + angle
        rotation = np.array(
            [[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]]
        )
        slope = dip @ np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        slope += rng.uniform(-0.28, 0.28, 2)
        origin = np.r_[xy * 0.1, a["z"][j, i] - datum - h]
        # A tapered foot extends into the parent clast. A stronger cap projects
        # past it. Both halves of a joint seat on the same bedding plane.
        bed = [-slope[0], -slope[1], 1.0]
        cut = rng.uniform(0.68, 0.89)
        width = rng.uniform(0.68, 0.98)
        lean = rng.uniform(-0.25, 0.25)
        sides = []
        for k in range(8):
            b = k * np.pi / 4 + rng.uniform(-0.17, 0.17)
            sides.append(
                [
                    np.cos(b),
                    np.sin(b) / width,
                    lean * np.cos(b) + rng.uniform(-0.22, 0.32),
                    rng.uniform(0.76, 1.0),
                ]
            )
        parts = []
        if h > 0.72 and rng.random() < 0.54 + 0.23 * hard:
            foot = [[x, y, z, d * 0.84] for x, y, z, d in sides]
            parts.append(foot + [[*bed, cut], [0, 0, -1, 1.25]])
            bottom = [*np.negative(bed), -cut]
        else:
            bottom = [0, 0, -1, 1.25]
        cap = sides + [bottom, [*bed, 1.16 + 0.2 * hard]]
        for k in range(5):
            phi = k * 2 * np.pi / 5 + rng.uniform(-0.45, 0.45)
            cap.append(
                [0.89 * np.cos(phi), 0.89 * np.sin(phi), 1, rng.uniform(1.09, 1.76)]
            )
        if h > 0.8 or rng.random() < 0.3 + 0.5 * fracture:
            joint = np.array([1.0, rng.uniform(-0.45, 0.45), rng.uniform(-0.27, 0.27)])
            offset = rng.uniform(-0.23, 0.23)
            gap = 0.015 + 0.037 * fracture
            parts.extend(
                cap + [[*(sign * joint), sign * offset - gap]] for sign in (-1, 1)
            )
        else:
            parts.append(cap)
        wear = 0.24 + 0.52 * fracture + 0.24 * (1 - hard)
        erosion = np.random.default_rng(
            [int(seed), *(int(t) % 2**64 for t in key), 713]
        )
        # Plane retreat increases on upward and windward faces of weak beds.
        for plane in cap:
            x, y, z, d = plane
            if z <= 0 or plane is bottom:
                continue
            exposure = max(0.0, x * np.cos(t) - y * np.sin(t) + 0.55 * z)
            plane[3] -= wear * (0.035 + 0.13 * exposure) * erosion.uniform(0.55, 1.0)
        for anchor, chip in debris(a, j, i, origin, h, erosion, wear):
            if (
                chip_radius is not None
                and max(
                    abs(anchor[0] - c.shape[0] // 2), abs(anchor[1] - c.shape[1] // 2)
                )
                > chip_radius
            ):
                continue
            if anchors is not None:
                anchors.append(anchor)
            chips.append(chip)
        alteration = (
            np.clip(a["weathered"][j, i] / 0.025, 0, 1) if "weathered" in a else 0.0
        )
        rounding = np.clip(0.44 * wear + 0.34 * alteration + 0.22 * (1 - hard), 0, 1)
        for part in parts:
            shape = worn_cap(part, rounding, erosion)
            if shape.size:
                pieces.append(origin + h * (shape @ rotation))
    walls = list(seams(a, owners, datum))
    if stats is not None:
        stats.update(
            chips=len(chips),
            wall_sections=len(walls),
            wall_triangles=sum(map(len, walls)),
            chip_triangles=sum(map(len, chips)),
        )
    spurs = list(buttresses(a, center_mm, datum, seed)) if "ice" in a else []
    if stats is not None:
        stats.update(spur_blocks=len(spurs), spur_triangles=sum(map(len, spurs)))
    cliffs = list(cliff_blocks(a, center_mm, datum, seed)) if "ice" in a else []
    if stats is not None:
        stats.update(
            cliff_blocks=len(cliffs),
            secondary_joints=sum(key[-1] == 1 for key, _, _ in cliffs),
            cliff_triangles=sum(len(t) for _, t, _ in cliffs),
            split_slabs=sum(int(split) for _, _, split in cliffs),
        )
    pieces.extend(t for _, t, _ in cliffs)
    pieces.extend(spurs)
    pieces.extend(walls)
    pieces.extend(chips)
    if not pieces:
        return np.empty((0, 3, 3), "<f4")
    return np.concatenate(pieces).astype("<f4")


def envelope(z, triangles):
    """Rasterise vertical intersections for lighting and exposed soffit checks."""
    top = z.copy()
    nearest = np.full_like(z, np.inf)
    underside = np.zeros_like(z, bool)
    winding = np.zeros_like(z, int)
    for tri in triangles.astype(float):
        a, b, c = tri
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-10:
            continue
        ij = tri[:, :2] * 10 + np.array(z.shape[::-1]) // 2
        x, y = np.maximum(0, np.ceil(ij.min(axis=0)).astype(int))
        X, Y = np.minimum(z.shape[::-1], np.floor(ij.max(axis=0)).astype(int) + 1)
        if X <= x or Y <= y:
            continue
        dx = (np.arange(x, X) - ij[0, 0]) * 0.1
        dy = (np.arange(y, Y)[:, None] - ij[0, 1]) * 0.1
        s, t = (dx * v[1] - dy * v[0]) / det, (dy * u[0] - dx * u[1]) / det
        active = (s >= 0) & (t >= 0) & (s + t <= 1)
        height = a[2] + s * u[2] + t * v[2]
        sl = np.s_[y:Y, x:X]
        np.maximum(top[sl], height, out=top[sl], where=active)
        winding[sl] += (active & (height > z[sl])) * (1 if det > 0 else -1)
        hit = active & (height > z[sl]) & (height < nearest[sl])
        nearest[sl][hit] = height[hit]
        underside[sl][hit] = det < 0
    return top, np.where(underside & (winding == 0), nearest - z, 0.0)


def debris(a, j, i, origin, h, rng, wear):
    """Shed splinters down the local slope. Each lands on a 10 cm sample."""
    z = a["z"]
    r = max(3, round(10 * h))
    if min(j, i, z.shape[0] - 1 - j, z.shape[1] - 1 - i) < r:
        return

    def level(y, x):
        return z[y, x] - a["clasts"][y, x]

    downhill = np.arctan2(
        level(j - r, i) - level(j + r, i), level(j, i - r) - level(j, i + r)
    )
    for _ in range(round(3 + 8 * wear + 3 * h)):
        angle = downhill + rng.normal(0, 1.05)
        distance = h * rng.uniform(1.05, 2.4) + rng.uniform(0.05, 0.48)
        dx, dy = np.rint(
            10 * distance * np.array([np.cos(angle), np.sin(angle)])
        ).astype(int)
        y, x = j + dy, i + dx
        if not (0 <= y < z.shape[0] and 0 <= x < z.shape[1]):
            continue
        if z[y, x] >= z[j, i] or a["water"][y, x] > z[y, x] or a["clasts"][y, x] > 0.24:
            continue
        p = origin + [dx * 0.1, dy * 0.1, z[y, x] - z[j, i] + h]
        size = min(0.24, h * 0.32) * rng.uniform(0.35, 1)
        theta = angle + np.arange(5) * 2 * np.pi / 5 + rng.uniform(-0.21, 0.21, 5)
        rim = np.column_stack(
            (np.cos(theta), np.sin(theta), rng.uniform(-0.23, 0.25, 5))
        )
        rim *= rng.uniform(0.71, 1.16, (5, 1))
        rim[:, 1] *= rng.uniform(0.48, 0.95)
        # Irregular broken shoulders keep the tips from looking like pyramids.
        tip = np.array([0.17, -0.18, rng.uniform(0.32, 0.75)])
        bottom = np.array([-0.09, 0.06, -0.83])
        # Preserve subsequent particle positions with a separate weathering key.
        chip_rng = np.random.default_rng(
            [int(xy) % 2**32 for xy in (int(size * 1e10), int(angle * 1e8))]
        )
        inset = chip_rng.uniform(0.28, 0.65, (5, 1)) * (0.72 + 0.35 * wear)
        shoulder = rim + (tip - rim) * inset
        shoulder[:, :2] += inset * 0.24 * rim[:, :2]
        faces = []
        for k in range(5):
            n = (k + 1) % 5
            lft, right = rim[k], rim[n]
            upper, b = shoulder[k], shoulder[n]
            faces.extend(
                ((lft, right, b), (lft, b, upper), (upper, b, tip), (right, lft, bottom))
            )
        yield (y, x), p + size * np.array(faces)


def seams(a, owners, datum):
    """Connect nearby dry exposures within one bed and fault compartment."""
    # PERF (Rust): Pair checks grow quadratically with exposure count. Measure
    # candidate rejection before replacing this loop with spatial bins.
    for k, (j, i, h) in enumerate(owners):
        for y, x, g in owners[k + 1 :]:
            delta = np.array([x - i, y - j])
            length = np.linalg.norm(delta) * 0.1
            r = min(g, h)
            if not 1.75 * r < length < 4.2 * r or any(
                a[f][j, i] != a[f][y, x] for f in ("block", "layer")
            ):
                continue
            t = np.linspace(0, 1, 1 + int(np.ceil(length * 12)))
            ys, xs = np.rint([j + t * (y - j), i + t * (x - i)]).astype(int)
            z = a["z"][ys, xs] - datum
            if any(np.any(a[f][ys, xs] != a[f][j, i]) for f in ("block", "layer")):
                continue
            if (a["water"][ys, xs] > a["z"][ys, xs]).any():
                continue
            # A common dipping roof bridges the shoulders. Reject incised gullies.
            line = z[0] + t * (z[-1] - z[0])
            if (line - z).max() > 1.85 * r or abs(z[-1] - z[0]) > 0.68 * length:
                continue
            u, v = delta * 0.1 / length
            transform = np.array(
                [[length * u, length * v, z[-1] - z[0]], [-r * v, r * u, 0], [0, 0, r]]
            )
            start = np.array(
                [
                    (i - a["z"].shape[1] // 2) * 0.1,
                    (j - a["z"].shape[0] // 2) * 0.1,
                    z[0],
                ]
            )
            cuts = np.linspace(0, 1, 1 + int(np.ceil(length / (1.1 * r))))
            for m, (left, right) in enumerate(zip(cuts, cuts[1:])):
                # Both sides of a fracture share its inclined normal.
                def tilt(n):
                    return 0.042 * np.sin(4 * n + u)

                top = 0.03 + 0.11 * np.sin(8 * left + v)
                planes = [
                    [1, 0.035, tilt(m + 1), right - 0.005],
                    [-1, -0.035, -tilt(m), -left - 0.005],
                    [0, 0, -1, 2.1],
                    [0, 0, 1, top],
                    [0, 1, 0.08, 0.54],
                    [0, -1, 0.19, 0.59],
                    [0, 1, 1, 0.31 + top],
                    [0, -1, 1, 0.23 + top],
                    [0.35, 0, 1, 0.35 * right + top - 0.05],
                ]
                yield start + solid(planes) @ transform


def weather_spur(tri):
    """Split every shared edge identically, then weather the exposed faces."""
    for _ in range(2):
        a, b, c = tri.transpose(1, 0, 2)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        tri = np.concatenate(
            [
                np.stack(f, axis=1)
                for f in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
            ]
        )
    x, y, z = tri.transpose(2, 0, 1)
    bed = z - 0.15 * x + 0.1 * y
    # Positive diagonal derivatives keep the warp from folding back.
    x += 0.23 * np.sin(1.7 * bed + 0.4 * y) + 0.07 * np.cos(4 * bed)
    y += 0.19 * np.sin(1.8 * bed + 0.54 * x)
    z += 0.13 * np.sin(1.34 * x + 0.67 * y) + 0.06 * np.cos(2.4 * y)
    return tri


def buttresses(a, center_mm, datum, seed):
    """Fractured spurs rooted on steep faces. Anchor positions are global decimetres."""
    z = a["z"]
    ny, nx = z.shape
    cx, cy = center_mm // 100
    step = 126
    reach = min(420, nx // 2 - 40, ny // 2 - 40)
    # PERF (Rust): share each fracture's clipped vertices and avoid testing
    # every plane triplet again when subdividing a parent rock.
    for gy in range((cy - reach) // step, (cy + reach) // step + 1):
        for gx in range((cx - reach) // step, (cx + reach) // step + 1):
            rng = np.random.default_rng([int(seed), 912, gx % 2**32, gy % 2**32])
            dx, dy = (gx * step - cx, gy * step - cy) + rng.integers(16, step - 16, 2)
            if max(abs(dx), abs(dy)) > reach:
                continue
            j, i = ny // 2 + dy, nx // 2 + dx
            if a["water"][j, i] >= z[j, i] or a["ice"][j, i] > 7:
                continue
            # Estimate the face over eight metres so individual clasts don't
            # trigger large formations. Strong beds retain larger projections.
            sx = (z[j, i + 40] - z[j, i - 40]) / 8
            sy = (z[j + 40, i] - z[j - 40, i]) / 8
            slope = np.hypot(sx, sy)
            hard = a["resistance"][j, i]
            if (
                slope < 0.39
                or slope >= 0.92
                or rng.random() > 0.26 + 0.38 * hard + 0.27 * min(slope, 1)
            ):
                continue
            origin = np.array([dx * 0.1, dy * 0.1, z[j, i] - datum])
            angle = np.arctan2(sy, sx) + rng.uniform(-0.35, 0.35)
            c, s = np.cos(angle), np.sin(angle)
            radius = rng.uniform(2.4, 4.6)
            high = min(
                15.0, (2.8 + 5 * slope) * (0.64 + 0.47 * hard) * rng.uniform(0.8, 1.34)
            )
            transform = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            # Common bedding and one oblique fracture split a rooted spur.
            lean = rng.uniform(-0.19, 0.17)
            dip = rng.uniform(-0.23, 0.23)
            sides = []
            for n in range(8):
                t = n * np.pi / 4 + rng.uniform(-0.17, 0.17)
                sides.append(
                    [
                        np.cos(t),
                        np.sin(t) * 0.77,
                        lean * np.cos(t) + rng.uniform(0.02, 0.13),
                        radius * rng.uniform(0.78, 1.08),
                    ]
                )
            split = np.array([0.21, 1.0, rng.uniform(-0.09, 0.09)])
            for side in (-1, 1):
                top = high * rng.uniform(0.64, 1.05)
                planes = sides + [
                    [*(side * split), -0.045],
                    [0, 0, -1, radius + 2],
                    [-0.22, dip, 1, top],
                    [-0.91, dip, 1, top + radius * 0.36],
                    [0.33, -0.77 * side, 1, top + radius * 0.39],
                ]
                part = solid(planes)
                if not part.size:
                    continue
                tri = origin + weather_spur(part) @ transform
                if np.max(abs(tri)) > 51.2:
                    continue
                # Both halves must intersect the terrain at their own foot.
                foot = tri.reshape(-1, 3)
                foot = foot[foot[:, 2] < origin[2] - radius - 1.79]
                if not len(foot):
                    continue
                iy, ix = (
                    np.rint(foot[:, 1] * 10).astype(int) + ny // 2,
                    np.rint(foot[:, 0] * 10).astype(int) + nx // 2,
                )
                if min(iy.min(), ix.min()) < 0 or iy.max() >= ny or ix.max() >= nx:
                    continue
                if not np.any(foot[:, 2] < z[iy, ix] - datum):
                    continue
                yield tri
