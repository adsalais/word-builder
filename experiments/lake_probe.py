"""Controlled changes in lake extent on the padded relief trial."""

import numpy as np
import heapq
from relief_probe import CORE, N, H, P, accumulate, run
from render_map import draw_map


def basins(lake):
    N = lake.shape[1]
    active = lake.ravel().tolist()
    groups = []
    for i in np.flatnonzero(lake):
        if not active[i]:
            continue
        queue = [int(i)]
        active[i] = False
        for j in queue:
            for d in (-N - 1, -N, -N + 1, -1, 1, N - 1, N, N + 1):
                k = j + d
                if active[k]:
                    active[k] = False
                    queue.append(k)
        groups.append(np.array(queue))
    return groups


def describe(label, sea, lake, depth):
    use = np.zeros_like(lake)
    use[CORE] = True
    areas = sorted([use.flat[g].sum() / 64 for g in basins(lake)], reverse=True)
    print(
        label,
        "lake %.3f sea %.3f dry %.3f largest3_km2"
        % (
            100 * lake[CORE].mean(),
            100 * sea[CORE].mean(),
            100 * (~(sea | lake))[CORE].mean(),
        ),
        *("%.2f" % v for v in areas[:3]),
        "at_least_1km2",
        sum(a >= 1 for a in areas),
        "peak_depth %.1f" % depth[CORE].max(),
    )


def outlets(z, lake, r, depth, q, cap):
    N = len(z)
    # Find bounded low-cost spillways. Keep a low sill
    # above the ocean so a basin cannot turn into an inlet by construction.
    cut = z.copy()
    for g in basins(lake):
        i = g[depth.flat[g].argmax()]
        spill = z.flat[i] + depth.flat[i]
        j = i
        while lake.flat[j]:
            j = r[j]
        if q.flat[j] <= 0:
            continue
        drop = min(
            cap * (q.flat[j] / 2e7) ** 0.25, cap, depth.flat[i] + 0.5, spill - 0.5
        )
        if drop <= 0:
            continue
        goal = max(0.5, spill - drop)
        # Seek a low saddle, and commit only a complete link to lower
        # conditioned terrain. No isolated trenches below a lake.
        queue = [(0.0, int(i))]
        distance = {int(i): 0.0}
        parent = {int(i): None}
        end = None
        while queue and len(distance) < 50000:
            cost, u = heapq.heappop(queue)
            if cost != distance[u]:
                continue
            if z.flat[u] + depth.flat[u] < goal:
                end = u
                break
            for d in (-N - 1, -N, -N + 1, -1, 1, N - 1, N, N + 1):
                v = u + d
                if v < 0 or v >= z.size:
                    continue
                height = z.flat[v]
                if height > goal + cap:
                    continue
                score = cost + (0.5 + max(0, height - goal)) * (
                    1 if abs(d) in (1, N) else 1.414214
                )
                if score < distance.get(v, np.inf):
                    distance[v] = score
                    parent[v] = u
                    heapq.heappush(queue, (score, v))
        if end is None:
            continue
        path = []
        while end is not None:
            path.append(end)
            end = parent[end]
        if len(path) > 200:
            continue
        for u in path:
            cut.flat[u] = min(cut.flat[u], goal)
    # Relax only newly cut scarps, leaving all existing slopes untouched.
    for _ in range(3):
        prev = cut.copy()
        for axis in (0, 1):
            for d in (-1, 1):
                neighbor = np.roll(prev, d, axis)
                touched = neighbor < np.roll(z, d, axis)
                cut = np.minimum(cut, np.where(touched, neighbor + H * 0.55, cut))
    return np.maximum(cut, z - cap)


def experiment(seed, data):
    z, sea, lake, idx, r, depth, area, q = data
    print("seed", seed)
    describe("original", sea, lake, depth)
    for cap in (45, 100):
        new = outlets(z, lake, r, depth, q, cap)
        ocean, wet, _, rec, water, catch, flow = accumulate(new)
        assert np.array_equal(ocean, sea)
        describe("cut" + str(cap), ocean, wet, water)
        print(
            "peak cut %.2f m volume %.2f Mm3"
            % ((z - new).max(), (z - new).sum() * H**2 / 1e6)
        )
        draw_map(
            seed,
            new[CORE],
            ocean[CORE],
            wet[CORE],
            water[CORE],
            ((catch >= 5e6) & ~(ocean | wet))[CORE],
            flow,
            rec,
            N,
            P,
            "lake" + str(cap),
        )


if __name__ == "__main__":
    import sys
    import contextlib
    import io

    for seed in map(int, sys.argv[1:] or [7, 42, 137]):
        with contextlib.redirect_stdout(io.StringIO()):
            data = run(seed)
        experiment(seed, data)
