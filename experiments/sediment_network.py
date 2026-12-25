"""Primary atlas drainage. Per-flood reach inputs in cubic metres, fines first."""

from graphlib import TopologicalSorter
from pathlib import Path
import numpy as np
from migration import history, FLOODS


def link(world, target, index):
    """Walk atlas receivers across unmapped channels and lake cells."""
    a, (rows, n) = world.data, world.data["z"].shape
    seen = set()
    lakes = 0
    while target not in index:
        if not 0 <= target < rows * n:
            return None, lakes, "boundary"
        if a["sea"].flat[target]:
            return None, lakes, "sea"
        if target in seen:
            raise ValueError("cyclic atlas receiver chain")
        seen.add(target)
        lakes += int("lake" in a and a["lake"].flat[target])
        s = int(a["step"].flat[target])
        if s == 0:
            return None, lakes, "basin"
        dy = round(s / (n + 64))
        dx = s - dy * (n + 64)
        y, x = divmod(target, n)
        if not (0 <= x + dx < n and 0 <= y + dy < rows):
            return None, lakes, "boundary"
        target += dy * n + dx
    return index[target], lakes, "reach"


class Network:
    def __init__(self, reaches):
        self.r = reaches
        ids = {int(i): k for k, i in enumerate(reaches.ids)}
        self.links = [link(reaches.world, int(t), ids) for t in reaches.target]
        self.parents = [[] for _ in self.links]
        for k, (dst, _, _) in enumerate(self.links):
            if dst is not None:
                self.parents[dst].append(k)
        self.order = list(
            TopologicalSorter(dict(enumerate(self.parents))).static_order()
        )
        self.rank = {k: i for i, k in enumerate(self.order)}
        shape = (len(self.links), len(FLOODS), 2)
        self.inlet = np.zeros(shape)
        self.export = np.zeros(shape)
        self.fresh = np.zeros(shape)
        self.stock = np.zeros(shape)
        self.trap = np.zeros(shape)
        self.done = np.zeros(len(self.links), bool)

    def inputs(self, k):
        """Stable atlas order, independent of the order in which windows request reaches."""
        if self.done[k]:
            return self.inlet[k]
        result = np.zeros_like(self.inlet[k])
        for p in self.parents[k]:
            if not self.done[p]:
                raise ValueError("unresolved tributary")
            result += self.export[p] - self.trap[p]
        return result

    def commit(self, k, inlet, records):
        self.inlet[k] = inlet
        for array, key in (
            (self.export, "export"),
            (self.fresh, "fresh"),
            (self.stock, "stock"),
        ):
            array[k] = [record[key + "_by_grain"] for record in records]
        # Independent settling per lake cell. Flux leaving the final lake cell
        # continues downstream. Coefficients are illustrative, storage is permanent.
        length = self.links[k][1]
        self.trap[k] = self.export[k] * (1 - np.array([0.78, 0.24]) ** length)
        residual = (
            np.cumsum(inlet + self.fresh[k] - self.export[k], axis=0) - self.stock[k]
        )
        if np.max(abs(residual)) > 1.0e-6:
            raise ArithmeticError("reach sediment budget")
        self.done[k] = True

    def resolve(self, k=None):
        # PERF (Rust): cache compact per-event grain totals, not the meshes or
        # full cross sections of an upstream basin. Benchmark independent tributaries.
        if k is None:
            order = self.order
        else:
            pending = list(self.parents[k])
            subset = set()
            while pending:
                p = pending.pop()
                if not self.done[p] and p not in subset:
                    subset.add(p)
                    pending.extend(self.parents[p])
            order = sorted(subset, key=self.rank.__getitem__) if subset else ()
        for p in order:
            if self.done[p]:
                continue
            records = []
            inlet = self.inputs(p)
            history(
                self.r.world,
                self.r.original(p, 65),
                records=records,
                feedback=self.r.feedback,
                inlet=inlet,
            )
            self.commit(p, inlet, records)

    def save(self, path):
        if not self.done.all():
            raise ValueError("incomplete network")
        np.savez_compressed(
            path,
            key=self.signature(),
            ids=self.r.ids,
            inlet=self.inlet,
            export=self.export,
            fresh=self.fresh,
            stock=self.stock,
            trap=self.trap,
        )

    def signature(self):
        from hashlib import sha256

        h = sha256((self.r.world.key + str(self.r.feedback)).encode())
        for file in ("migration.py", "bank_cycle.py", "sediment_network.py"):
            h.update(Path(__file__).with_name(file).read_bytes())
        return h.hexdigest()

    def load(self, path):
        with np.load(path, allow_pickle=False) as data:
            if str(data["key"]) != self.signature() or not np.array_equal(
                data["ids"], self.r.ids
            ):
                raise ValueError("different sediment recipe or atlas")
            for key in ("inlet", "export", "fresh", "stock", "trap"):
                a = data[key]
                if (
                    a.shape != self.inlet.shape
                    or not np.isfinite(a).all()
                    or a.min() < -1e-8
                ):
                    raise ValueError("invalid sediment cache")
                getattr(self, key)[:] = a
        self.done[:] = True
