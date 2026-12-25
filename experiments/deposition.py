"""Chronological beds, bottom to top. Thicknesses in solid-equivalent metres."""

from dataclasses import dataclass
import numpy as np
import bed_motion

AGE = 4
BURIAL = 6.0
# Source environments. The eruption phase precedes sedimentation each epoch.
ARC, HOT, ASH, SHORE, OFFSHORE, LAKE, LAND = range(7)
ROCK = np.array([2, 1, 9, 5, 16, 16, 5], dtype="u1")
VERSION = 1


@dataclass
class Bed:
    epoch: int
    cell: np.ndarray
    source: np.ndarray
    loose: np.ndarray
    solid: np.ndarray
    birth: np.ndarray


class Record:
    def __init__(self, shape):
        self.beds = []
        self.motion = bed_motion.Motion(shape)
        self.shape = shape
        self.top = np.full(shape, -1, dtype=np.int16)
        self.cap = np.zeros(shape)
        self.hot = np.zeros(shape)
        self.cemented = 0.0
        self.stripped = 0.0

    def add(self, k, h, source, solid=False):
        cell = np.flatnonzero(h > 1e-9)
        if not cell.size:
            return
        t = h.ravel()[cell].copy()
        zero = np.zeros_like(t)
        src = np.broadcast_to(source, self.shape).ravel()[cell].astype("u1")
        self.beds.append(
            Bed(
                k,
                cell,
                src,
                zero if solid else t,
                t if solid else zero,
                self.motion.snapshot(cell),
            )
        )

    def seal(self, k, stock, flow=None):
        # The maximum solid interval grows from the bottom. A lava cover
        # immediately locks the loose column below it into the solid stack.
        room = np.maximum(stock.ravel() - BURIAL, 0.0)
        if flow is not None:
            room = np.where(flow.ravel() > 1e-9, stock.ravel(), 0.0)
        for b in self.beds:
            if flow is None and k - b.epoch < AGE:
                break
            i = b.cell
            amount = np.minimum(room[i], b.loose)
            b.loose -= amount
            b.solid += amount
            room[i] -= amount
            stock.flat[i] -= amount
            self.cemented += float(amount.sum())
        np.maximum(stock, 0, out=stock)

    def eruption(self, k, stock, lava, hot):
        self.seal(k, stock, lava)
        self.add(k, lava, np.where(lava < 12, ASH, np.where(hot, HOT, ARC)), True)
        self.refresh()

    def finish(self, k, stock, retained, cut, source):
        # PERF (Rust) Traverse only touched stacks. Vectorised Python scans
        # cohorts even where no erosion reaches the bed.
        remaining = np.maximum(cut.ravel(), 0.0).copy()
        for b in reversed(self.beds):
            i = b.cell
            loss = np.minimum(b.solid, remaining[i])
            b.solid -= loss
            remaining[i] -= loss
            self.stripped += float(loss[b.source >= SHORE].sum())
        # Preserve the oldest part left after each process. Same-epoch
        # additions cannot restore the age of sediment that was washed away.
        keep = np.maximum(0, np.minimum(retained, stock)).ravel().copy()
        for b in self.beds:
            i = b.cell
            b.loose = np.minimum(b.loose, keep[i])
            keep[i] -= b.loose
            alive = (b.loose > 1e-9) | (b.solid > 1e-9)
            if not alive.all():
                b.birth = b.birth[:, alive]
                b.cell, b.source, b.loose, b.solid = (
                    v[alive] for v in (b.cell, b.source, b.loose, b.solid)
                )
        self.beds = [b for b in self.beds if b.cell.size]
        self.add(
            k, stock - np.minimum(retained, stock) + keep.reshape(self.shape), source
        )
        self.seal(k, stock)
        self.refresh()

    def refresh(self):
        self.top.fill(-1)
        self.cap.fill(0.0)
        self.hot.fill(0.0)
        for b in self.beds:
            ok = b.solid > 1e-9
            i = b.cell[ok]
            source = b.source[ok]
            self.top.flat[i] = ROCK[source]
            # Only unbroken volcanic beds at the surface form an exposed cap.
            self.cap.flat[i] = np.where(
                source < SHORE, self.cap.flat[i] + b.solid[ok], 0.0
            )
            self.hot.flat[i] = np.where(
                source < SHORE, self.hot.flat[i] + (source == HOT) * b.solid[ok], 0.0
            )

    def export(self, core):
        # Sparse events. Uncemented material remains in the mobile stock.
        ids = np.full(self.shape, -1, dtype=np.int32)
        ids[core] = np.arange(ids[core].size).reshape(ids[core].shape)
        rows = [np.empty((0, 4))]
        motions = [np.empty((0, 3), dtype="i1")]
        for b in self.beds:
            cells = ids.ravel()[b.cell]
            ok = (cells >= 0) & (b.solid > 1e-9)
            if ok.any():
                codes = self.motion.encode(b.cell[ok], b.birth[:, ok])
                # Boundary tents lack their mirror half outside the atlas.
                y, x = np.unravel_index(cells[ok], ids[core].shape)
                codes[
                    (x == 0)
                    | (y == 0)
                    | (x == ids[core].shape[1] - 1)
                    | (y == ids[core].shape[0] - 1)
                ] = 0
                motions.append(codes)
                rows.append(
                    np.column_stack(
                        (
                            cells[ok],
                            np.full(ok.sum(), b.epoch),
                            b.source[ok],
                            b.solid[ok],
                        )
                    )
                )
        cells, epochs, sources, h = np.concatenate(rows).T
        return dict(
            beds_version=VERSION,
            motion_version=bed_motion.VERSION,
            bed_motion=np.concatenate(motions),
            bed_cell=cells.astype("u4"),
            bed_epoch=epochs.astype("u4"),
            bed_source=sources.astype("u1"),
            bed_height=h.astype("f4"),
        )


def load(src, a):
    if "beds_version" not in src:
        return
    if int(src["beds_version"]) != VERSION:
        raise ValueError("unsupported bed history")
    ids, epochs, sources, h = [
        src[k] for k in ("bed_cell", "bed_epoch", "bed_source", "bed_height")
    ]
    for v, t in zip((ids, epochs, sources, h), ("u4", "u4", "u1", "f4")):
        if v.ndim != 1 or v.shape != ids.shape or v.dtype != np.dtype(t):
            raise ValueError("invalid bed field")
    if (
        np.any(ids >= a["z"].size)
        or np.any(sources >= len(ROCK))
        or np.any(epochs == 0)
        or not np.all(np.isfinite(h) & (h > 0))
    ):
        raise ValueError("invalid bed record")
    order = epochs.astype(np.int64) * 2 + (sources >= SHORE)
    if np.any(np.diff(order) < 0) or np.any(
        (order[1:] == order[:-1]) & (ids[1:] <= ids[:-1])
    ):
        raise ValueError("out of order or duplicate bed")
    # Group by event, then by cell. Rebuild a sparse cell index for local queries.
    ix = np.argsort(ids, kind="stable")
    a.update(
        bed_offsets=np.r_[0, np.cumsum(np.bincount(ids, minlength=a["z"].size))],
        bed_event=order[ix],
        bed_source=sources[ix],
        bed_height=h[ix],
    )
    bed_motion.load(src, a, ix)


def local_events(a, bx, by):
    height, n = a["z"].shape
    x = np.clip(bx, 0, n - 1)
    y = np.clip(by, 0, height - 1)
    left, right = int(x.min()), min(n, int(x.max()) + 2)
    bottom, top = int(y.min()), min(height, int(y.max()) + 2)
    offset = a["bed_offsets"]
    # Gather contiguous row segments only, independent of atlas area.
    rows = []
    for j in range(bottom, top):
        start = j * n + left
        stop = j * n + right
        if offset[stop] > offset[start]:
            cells = np.repeat(
                np.arange(right - left), np.diff(offset[start : stop + 1])
            )
            rows.append(
                (
                    np.arange(offset[start], offset[stop]),
                    cells + (j - bottom) * (right - left),
                )
            )
    if not rows:
        return ()
    idx, pos = (np.concatenate(v) for v in zip(*rows))
    event = a["bed_event"][idx]
    result = []
    for key in np.unique(event)[::-1]:
        subset = event == key
        records = idx[subset]
        src = a["bed_source"][records]
        parts = []
        for code in np.unique(src):
            grid = np.zeros((top - bottom, right - left))
            mask = src == code
            grid.flat[pos[subset][mask]] = a["bed_height"][records[mask]]
            motion = None
            if "bed_motion" in a:
                q = a["bed_motion"][records[mask]]
                if q[:, :2].any():
                    motion = np.zeros((*grid.shape, 3), dtype="i1")
                    motion.reshape(-1, 3)[pos[subset][mask]] = q
                    offset = np.zeros_like(grid)
                    offset.flat[pos[subset][mask]] = a["bed_offset"][records[mask]]
                    motion = (motion, offset)
            parts.append((code, grid, motion))
        result.append((key, parts))
    return x - left, y - bottom, result


def overlay(events, roof, z, rock, unit, interpolate, provenance=False):
    if not events:
        return rock, unit
    depth = roof - z
    for event, total, source in intervals(events, interpolate):
        hit = (depth >= 0) & (depth < total)
        if provenance:
            rock = np.where(hit, event // 2, rock)
            unit = np.where(hit, source, unit)
        else:
            rock = np.where(hit, ROCK[source], rock)
            unit = np.where(hit, np.where(source < SHORE, 5, 7), unit)
        depth = depth - total
        if np.all(depth < 0):
            break
    if provenance:
        return rock.astype("u4"), unit.astype("i1")
    return rock.astype("u1"), unit.astype("u1")


def intervals(events, interpolate):
    """Surviving units from youngest to oldest, shared by queries and incision."""
    if not events:
        return
    x, y, beds = events
    # PERF (Rust) Traverse events only until all requested depths are resolved.
    # Interpolate thickness per facies, never IDs. Zero thickness pinches out.
    for event, parts in beds:
        total = 0.0
        best = 0.0
        source = 0
        for code, grid, motion in parts:
            t = bed_motion.thickness(grid, motion, x, y, interpolate)
            total = total + t
            source = np.where(t > best, code, source)
            best = np.maximum(best, t)
        yield event, total, source
