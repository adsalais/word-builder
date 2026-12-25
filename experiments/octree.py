"""Small sparse gameplay surface prototype. Mesh and collision use the same triangles."""

from math import floor
import numpy as np


def clip(poly, height, above):
    result = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        first = (a[2] >= height) == above
        second = (b[2] >= height) == above
        if first:
            result.append(a)
        if first != second:
            low, high = (a, b) if a[2] < b[2] else (b, a)
            t = (height - low[2]) / (high[2] - low[2])
            result.append(
                (
                    low[0] + t * (high[0] - low[0]),
                    low[1] + t * (high[1] - low[1]),
                    height,
                )
            )
    return result


def mesh(z, i, j, k):
    lo, hi = k * 6.4, (k + 1) * 6.4
    vertices = []
    lookup = {}
    triangles = []

    def index(p):
        if p not in lookup:
            lookup[p] = len(vertices)
            vertices.append(p)
        return lookup[p]

    points = [
        [(float(i + x) * 0.1, float(j + y) * 0.1, float(v)) for x, v in enumerate(row)]
        for y, row in enumerate(z)
    ]
    for y in range(64):
        for x in range(64):
            a, b = points[y][x : x + 2]
            c, d = points[y + 1][x : x + 2]
            for face in ([a, b, d], [a, d, c]):
                if max(p[2] for p in face) < lo or min(p[2] for p in face) >= hi:
                    continue
                polygon = clip(clip(face, lo, True), hi, False)
                ids = [index(p) for p in polygon]
                for n in range(1, len(ids) - 1):
                    tri = (ids[0], ids[n], ids[n + 1])
                    if len(set(tri)) == 3:
                        triangles.append(tri)
    return vertices, triangles


def build(world, level, x, y):
    """Cover one aligned root footprint for all intersecting signed z roots.
    Occupancy is exact for the sampled 10 cm triangular surface.
    """
    if not 0 <= level <= 3:
        raise ValueError("prototype limit: 51.2 m")
    side = 64 << level
    samples = world.sample(
        (x * side + np.arange(side + 1)) * 100, (y * side + np.arange(side + 1)) * 100
    )
    z = samples["z"]

    def bounds(depth, i, j):
        size = 64 << depth
        return z[j * size : j * size + size + 1, i * size : i * size + size + 1]

    scale = side * 0.1
    nodes = [
        (level, 0, 0, k)
        for k in range(floor(z.min() / scale), floor(z.max() / scale) + 1)
    ]
    roots = len(nodes)
    records = []
    vertices = []
    triangles = []
    for depth, i, j, k in nodes:
        mask = 0
        start = len(nodes) if depth else -1
        face = len(triangles)
        if depth:
            h = 6.4 * (1 << (depth - 1))
            for child in range(8):
                u = 2 * i + (child & 1)
                v = 2 * j + ((child >> 1) & 1)
                w = 2 * k + (child >> 2)
                block = bounds(depth - 1, u, v)
                if block.max() >= w * h and block.min() < (w + 1) * h:
                    mask |= 1 << child
                    nodes.append((depth - 1, u, v, w))
        else:
            verts, faces = mesh(bounds(0, i, j), 64 * i, 64 * j, k)
            offset = len(vertices)
            vertices.extend(verts)
            triangles.extend((a + offset, b + offset, c + offset) for a, b, c in faces)
        records.append(
            (
                depth,
                (x << (level - depth)) + i,
                (y << (level - depth)) + j,
                k,
                mask,
                start,
                face,
                len(triangles) - face,
            )
        )
    dtype = [
        ("level", "u1"),
        ("x", "<i4"),
        ("y", "<i4"),
        ("z", "<i4"),
        ("mask", "u1"),
        ("first", "<i4"),
        ("face", "<i4"),
        ("count", "<i4"),
    ]
    return dict(
        nodes=np.array(records, dtype=dtype),
        roots=roots,
        vertices=np.array(vertices),
        triangles=np.array(triangles, dtype=np.int32),
        origin_mm=np.array([x * side * 100, y * side * 100, 0]),
        **samples,
    )


def obj(tree, path):
    with open(path, "w") as stream:
        stream.write("# Terrain in metres. Local east, north, elevation.\n")
        np.savetxt(stream, tree["vertices"], fmt="v %.10f %.10f %.10f")
        np.savetxt(stream, tree["triangles"] + 1, fmt="f %d %d %d")


def index_volumes(triangles, depth=4):
    """Sparse local octree. Leaves reference faces by conservative AABB overlap."""
    half = 3.2 * (1 << depth)
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    if (low < -half).any() or (high > half).any():
        raise ValueError("rock outside octree root")
    pending = [(np.zeros(3), half, depth, np.arange(len(triangles)))]
    nodes, refs = [], []
    # PERF (Rust): Large faces can occur in many leaves. Track references per face
    # and peak queue length on steep cliffs before choosing the Rust layout.
    for center, r, level, ids in pending:
        mask = 0
        first = len(pending) if level else len(refs)
        if level:
            for child in range(8):
                point = center + np.array(
                    [1 if child & bit else -1 for bit in (1, 2, 4)]
                ) * (r / 2)
                hit = (
                    (low[ids] <= point + r / 2 + 1e-8)
                    & (high[ids] >= point - r / 2 - 1e-8)
                ).all(axis=1)
                if hit.any():
                    mask |= 1 << child
                    pending.append((point, r / 2, level - 1, ids[hit]))
        else:
            refs.extend(ids)
        nodes.append([mask, first, 0 if level else len(ids)])
    return np.asarray(nodes, "<u4"), np.asarray(refs, "<u4")
