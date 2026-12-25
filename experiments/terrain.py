"""Experimental mixed physical depths, geological controls and world-space sampling."""

from hashlib import sha256
from pathlib import Path
import numpy as np
from glacial_relief import surface
import midrelief
import scarps
import joints as joint_field
from outcrops import near_field
from sediment_network import Network
from migration import history, bank_shape, FLOODS
from materials import structure, LUT
import strata
import bed_erosion
from refine import Regions, HALO, SIZE, digest, interpolate, noise, draw

RUN = 8


def smooth(a):
    t = np.clip(a, 0, 1)
    return t * t * (3 - 2 * t)


def gullies(z, r, rain):
    # Local, truncated upstream area only. Never change the atlas discharge.
    dirs = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    slope = np.zeros_like(z)
    dest = np.full_like(z, -1, dtype=np.int8)
    for k, (i, j) in enumerate(dirs):
        dz = (z - np.roll(z, (-i, -j), (0, 1))) / (r * np.hypot(i, j))
        if i:
            dz[-1 if i > 0 else 0, :] = 0
        if j:
            dz[:, -1 if j > 0 else 0] = 0
        dest[dz > slope] = k
        slope = np.maximum(slope, dz)
    water = rain.copy()
    for _ in range(RUN):
        water = rain + sum(
            np.roll(np.where(dest == k, water, 0.0), step, (0, 1))
            for k, step in enumerate(dirs)
        )
    return np.clip(np.sqrt(water / 7) * slope * 5, 0, 1)


def geology(x, y, z, folds, seed):
    # A dipping bed sequence displaced by oblique, gently warped fault planes.
    t = draw(seed, "dip", 0, 0) * np.pi
    u = x * np.cos(t) + y * np.sin(t)
    v = y * np.cos(t) - x * np.sin(t)
    plane = (u + 0.42 * v + 185 * np.sin(v / 513) + 0.73 * z) / 1820
    block = np.floor(plane)
    joint = np.minimum(plane - block, 1 - plane + block)
    fracture = np.exp(-joint * 105)
    strat = z - 0.72 * folds - 0.13 * u - 0.035 * v - 39 * np.sin(1.7 * block)
    # Vary deposition rate through the stratigraphic column. Keep the
    # mapping monotone so adjacent beds never reverse their order.
    strat += 49 * np.sin(strat / 111) + 14 * np.sin(strat / 39)
    phase = (strat / 117) % 1
    thickness = 0.49 + 0.18 * np.sin(np.floor(strat / 117) * 2.34 + v / 5300)
    resistance = (
        smooth(phase / 0.08) * smooth((thickness - phase) / 0.08) * (1 - fracture)
    )
    return (
        resistance,
        fracture,
        block.astype(np.int32),
        np.floor(strat / 117).astype(np.int32),
    )


class Terrain(Regions):
    radius = HALO + RUN + 1

    def __init__(self, path):
        super().__init__(path)
        with np.load(path, allow_pickle=False) as src:
            extra = {
                k: src[k]
                for k in ("rain", "folds", "step", "width", "channel_depth", "water")
            }
            for k in ("sediment_flux", "settling", "biome", "temperature", "oases"):
                if k in src:
                    extra[k] = src[k]
            strata.load(src, self.data)
            for k in ("rockfall", "colluvium", "ice", "lava", "glacial_cut"):
                extra[k] = src[k] if k in src else np.zeros_like(self.data["z"])
        self.data.update(extra)
        self.key = sha256(
            (self.key + digest(self.data)).encode()
            + Path(strata.__file__).read_bytes()
            + Path(bed_erosion.__file__).read_bytes()
            + Path(strata.deposition.__file__).read_bytes()
            + Path(strata.deposition.bed_motion.__file__).read_bytes()
            + Path(__file__).read_bytes()
            + Path(__file__).with_name("outcrops.py").read_bytes()
            + Path(__file__).with_name("midrelief.py").read_bytes()
            + Path(__file__).with_name("scarps.py").read_bytes()
            + Path(__file__).with_name("joints.py").read_bytes()
            + Path(__file__).with_name("glacial_relief.py").read_bytes()
        ).hexdigest()
        self.plan = {}
        a = self.data
        for d in range(3, 7):
            side = SIZE >> d
            n, m = (v // side for v in self.shape)

            def blocks(k):
                return a[k].reshape(n, side, m, side)

            split = (np.ptp(blocks("z"), axis=(1, 3)) >= 150) | blocks("river").any(
                (1, 3)
            )
            self.plan[d] = (
                np.ones_like(split)
                if d == 3
                else split & self.plan[d - 1].repeat(2, 0).repeat(2, 1)
            )
        self.reaches = Reaches(self)

    def eligibility(self, d, x, y):
        if d <= 3:
            return np.ones((y.size, x.size))
        mask = self.plan[d]
        j, i = x // SIZE, y // SIZE
        u, v = x % SIZE, y % SIZE
        distance = np.full((y.size, x.size), 7.0)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not dx and not dy:
                    continue
                xx, yy = j + dx, i + dy
                valid = (xx >= 0) & (xx < len(mask)) & (yy >= 0) & (yy < len(mask))
                absent = valid & ~mask[yy % len(mask), xx % len(mask)]
                dist = np.hypot(
                    u if dx < 0 else SIZE - 1 - u if dx else 0,
                    v if dy < 0 else SIZE - 1 - v if dy else 0,
                )
                distance = np.where(absent, np.minimum(distance, dist), distance)
        return smooth(distance / 7) * mask[i, j]

    def bed_profile(self, x, y, r, bed):
        if "bed_offsets" in self.data:
            return bed_erosion.build(
                self, (x + 0.5) * r, (y + 0.5) * r, bed, HALO * 0.02 * r
            )
        return None

    def extension(self, d, x, y, coarse, drive, soft, activity, control):
        eligible = self.eligibility(d, x, y)
        r = self.h / 2**d
        resistance, joint, block, layer = geology(
            (x + 0.5) * r, (y + 0.5) * r, coarse, control(self.data["folds"]), self.seed
        )
        resolved = smooth(117 / (2 * r))
        fines = control(self.data["mat_fines"])
        # Historical beds are sampled at the transported rock surface. Keep
        # the initial topography independent of the internal contact geometry.
        if resolved > 0 and "bed_offsets" not in self.data:
            lith, _ = strata.column(self, (x + 0.5) * r, (y + 0.5) * r)(
                coarse - control(self.data["sediment"])
            )
            resistance, joint = strata.response(
                lith, resistance, joint, control(self.data["alteration"])
            )
            fines += resolved * (LUT["fines"][lith] - fines)
        resistance = 0.45 + (resistance - 0.45) * resolved
        joint *= resolved
        band = noise(self.seed, self.h, d, x, y) * r
        base = band * 0.04 * activity
        mask = eligible * activity
        modification = (
            band * (0.01 - 0.025 * soft)
            + r * (0.043 * (resistance - 0.4) - 0.075 * joint)
        ) * mask
        predictor = coarse + base + modification
        flow = gullies(predictor, r, control(self.data["rain"]))
        scour = flow * (1 - 0.65 * resistance)
        drive = np.clip(drive * (1 - 0.65 * resistance) + scour + 0.3 * joint, 0, 1)
        fine = np.rint(800 * fines + 200 * (1 - resistance)).astype(np.int64)
        return (
            predictor,
            drive,
            np.rint(mask * 1024).astype(np.int64),
            fine,
            scour,
            dict(
                layer=layer,
                block=block,
                resistance=resistance,
                fracture=joint,
                scour=scour,
                eligible=eligible,
                modification=modification,
            ),
        )

    def sample(
        self,
        xmm,
        ymm,
        spacing=100,
        cap=6,
        channels=True,
        details=True,
        bank_margin=0.0,
        hillslopes=True,
        cliffs=True,
    ):
        """One rectangular patch in integer mm. cap is for paired edge tests."""
        x = np.asarray(xmm, dtype=np.int64)[None, :]
        y = np.asarray(ymm, dtype=np.int64)[:, None]
        if (
            min(x.min(), y.min()) < 0
            or x.max() > self.shape[1] * self.h * 1000
            or y.max() > self.shape[0] * self.h * 1000
            or spacing < 100
            or not 3 <= cap <= 6
        ):
            raise ValueError("invalid sampling domain")
        if max(np.ptp(x), np.ptp(y)) > 2048 * spacing:
            raise ValueError("subdivide the sample request")
        bx, by = x / (self.h * 1000) - 0.5, y / (self.h * 1000) - 0.5

        def get(k):
            return interpolate(self.data[k], bx, by)

        z = surface(self.data["z"], bx, by)
        activity = np.clip(1 - 2 * interpolate(self.protected, bx, by), 0, 1)
        for d in range(1, 24):
            r = self.h / 2**d
            if 8000 * r <= 4 * spacing:
                break
            u, v = x / (1000 * r) - 0.5, y / (1000 * r) - 0.5
            nband = noise(self.seed, self.h, d, u, v)
            filt = smooth(2000 * r / spacing - 1)
            z += nband * 0.04 * r * activity * filt
            if d > 6:
                # Fine rock break-up uses the same keyed bands as the broad relief.
                # Weight by exposed substrate, with wavelengths in world metres.
                if d == 7:
                    rock, joints, _, _ = geology(
                        x / 1000, y / 1000, z, get("folds"), self.seed
                    )
                    intensity = get("mat_joint")
                    strength = get("mat_strength")
                    rock, joints = structure(rock, joints, strength, intensity)
                    exposure = activity * (0.25 + 0.75 * np.exp(-get("sediment") / 5))
                    texture = exposure * (0.35 + 0.65 * rock + 0.45 * joints)
                if d == 10:
                    warp = nband
                if d == 11:
                    patch = nband
                z += (
                    texture
                    * (0.52 * nband + 0.38 - abs(nband))
                    * min(0.65, 0.94 * r)
                    * filt
                )
            if d <= cap and 2000 * r > spacing:
                n, m = (v << d for v in self.shape)
                i, j = max(0, int(np.floor(u.min()))), max(0, int(np.floor(v.min())))
                w = min(m, int(np.floor(u.max())) + 2) - i
                h = min(n, int(np.floor(v.max())) + 2) - j
                if (
                    d >= 4
                    and not self.plan[d][
                        j // 256 : (j + h - 1) // 256 + 1,
                        i // 256 : (i + w - 1) // 256 + 1,
                    ].any()
                ):
                    continue
                # PERF (Rust): Adjacent requests may recompute overlapping ancestor windows.
                # Measure unique versus requested cells before choosing cache granularity.
                tile = self.window(d, i, j, w, h)
                z += interpolate(
                    tile["modification"] + tile["change"], u - i, v - j
                ) * smooth(2000 * r / spacing - 1)
        x, y = x / 1000, y / 1000
        if hillslopes:
            z += activity * midrelief.sample(self, x, y, spacing)
        talus = np.zeros_like(z)
        if hillslopes and cliffs:
            retreat, talus = scarps.sample(self, x, y, spacing)
            z += activity * retreat
        if spacing < 4000:
            intensity = LUT["joint"][strata.column(self, x, y)(z - get("sediment"))[0]]
            uv = joint_field.coords(self.seed, x, y, z)
            cracks = np.minimum(1, intensity * joint_field.damage(self.seed, uv, 1))
            if spacing < 800:
                hairline = np.minimum(
                    1, intensity * joint_field.damage(self.seed, uv, 0.25)
                ) * smooth((800 - spacing) / 600)
                cracks = np.maximum(cracks, 0.64 * hairline)
                z -= 0.092 * exposure * hairline
                joints = np.maximum(joints, cracks)
            z -= 0.32 * exposure * cracks * smooth((4000 - spacing) / 3000)
        if spacing < 800:
            # Fine stratification on bare, tilted outcrops. Vary bed spacing
            # along strike and attenuate before channel and bank fitting.
            strike = draw(self.seed, "dip", 0, 0) * np.pi
            u = x * np.cos(strike) + y * np.sin(strike)
            v = y * np.cos(strike) - x * np.sin(strike)
            offset = (
                z - 0.13 * u - 0.035 * v - 0.72 * get("folds") + 0.08 * np.sin(u * 0.75)
            )
            line = offset / 3.6 + 0.22 * np.sin(offset / 2.5) + 0.19 * warp
            bedding = np.tanh(3 * np.sin(2 * np.pi * line))
            groove = np.exp(
                -5
                * abs(
                    np.sin(0.92 * u + 0.33 * v + 0.41 * z + 1.6 * warp + 0.65 * patch)
                )
            )
            z += (
                texture
                * (
                    0.14 * bedding * smooth(0.5 + warp)
                    - 0.3 * groove * smooth(0.5 + patch)
                )
                * smooth((800 - spacing) / 600)
            )
        clasts = np.zeros_like(z)
        ledges = np.zeros_like(z)
        if details and spacing < 800:
            change, clasts, ledges = near_field(
                x,
                y,
                z,
                self.seed,
                spacing,
                activity,
                get("sediment"),
                get("rockfall") + 120 * talus,
                get("colluvium"),
                joints,
                rock,
                warp,
                patch,
            )
            z += change
        water = np.full_like(z, -np.inf)
        velocity = np.zeros_like(z) if bank_margin > 0 else None
        if channels:
            z, water = self.reaches.carve(x, y, z, bank_margin, velocity)
        hard, joint, block, layer = geology(x, y, z, get("folds"), self.seed)
        lith, unit = strata.column(self, x, y)(z - get("sediment"))
        hard, joint = strata.response(lith, hard, joint, get("alteration"))
        if spacing < 4000:
            joint = np.maximum(joint, cracks * smooth((4000 - spacing) / 3000))
        return dict(
            z=z,
            water=water,
            **({"velocity": velocity} if velocity is not None else {}),
            layer=layer,
            lithology=lith,
            unit=unit,
            block=block,
            resistance=hard,
            fracture=joint,
            clasts=clasts,
            talus=talus,
            ledges=ledges,
        )


class Reaches:
    """Canonical segmented curves shared by every patch. Elevations in metres."""

    def __init__(self, world, feedback=True):
        self.feedback = feedback
        self.world = world
        self.epoch = None
        self.paths = {}
        self.bank_records = {}
        self.corrections = {}
        a = world.data
        h = world.h
        i, j = np.where(a["river"])
        step = a["step"][i, j]
        n = a["z"].shape[1]
        dy = np.rint(step / (n + 64)).astype(int)
        dx = step - dy * (n + 64)
        self.start = np.column_stack(((j + 0.5) * h, (i + 0.5) * h))
        self.end = self.start + np.column_stack((dx, dy)) * h
        self.ids = i * n + j
        src = (i, j)
        dst = (i + dy, j + dx)
        self.ends = []
        for k in ("width", "channel_depth", "z", "q"):
            tail = a[k][dst]
            if k == "z":
                tail = np.where(a["sea"][dst], 0, tail + a["water"][dst])
            else:
                tail = np.where(a["river"][dst], tail, a[k][src])
            head = a[k][src]
            if k == "z":
                head = head + a["water"][src]
            self.ends.append((head, tail))
        self.bend = np.array(
            [
                (draw(world.seed, "bend", int(x), int(y)) - 0.5) * 0.24 * h
                for x, y in zip(j, i)
            ]
        )
        # A shared tangent through the strongest incoming tributary.
        indices = {int(id): i for i, id in enumerate(self.ids)}
        self.tangent = self.end - self.start
        self.target = (i + dy) * n + j + dx
        seen = set()
        for k in np.argsort(-a["q"][src], kind="stable"):
            index = indices.get(int(self.target[k]))
            if index is None or index in seen:
                continue
            seen.add(index)
            self.tangent[index] = 0.5 * (self.end[index] - self.start[k])
        self.downstream = [indices.get(int(id)) for id in self.target]
        self.network = Network(self)
        self.radius = 0.7 * h + max(120, 4 * a["width"].max())

    def path(self, k):
        # PERF (Rust): A touched reach retains all epochs. Check peak storage over many
        # regions and compare replay from checkpoints with keeping the full sequence.
        if k not in self.paths:
            self.network.resolve(k)
            inlet = self.network.inputs(k)
            records, corrections = [], []
            self.paths[k] = history(
                self.world,
                self.original(k, 65),
                records=records,
                inlet=inlet,
                feedback=self.feedback,
                corrections=corrections,
            )
            self.network.commit(k, inlet, records)
            self.bank_records[k] = records
            self.corrections[k] = corrections
        return self.paths[k]

    def points(self, k, epoch=None):
        epoch = self.epoch if epoch is None else epoch
        if epoch is not None:
            if not 0 <= epoch <= len(FLOODS):
                raise ValueError("invalid flood index")
            return self.path(k)[1][epoch][0]
        return self.original(k)

    def original(self, k, stations=17):
        delta = self.end[k] - self.start[k]
        normal = np.array([-delta[1], delta[0]]) / np.linalg.norm(delta)
        u = np.linspace(0, 1, stations)
        end = self.downstream[k]
        v = self.tangent[end] if end is not None else delta
        xy = (
            self.start[k]
            + u[:, None] * delta
            + (u * (1 - u) ** 2)[:, None] * (self.tangent[k] - delta)
            - (u**2 * (1 - u))[:, None] * (v - delta)
            + self.bend[k]
            * (np.sin(2 * np.pi * u) * np.sin(np.pi * u))[:, None]
            * normal
        )
        return np.column_stack([xy] + [a[k] + (b[k] - a[k]) * u for a, b in self.ends])

    def carve(self, x, y, z, bank_margin=0.0, velocity=None, epoch=None):
        epoch = self.epoch if epoch is None else epoch
        lo = np.array([x.min(), y.min()]) - self.radius
        hi = np.array([x.max(), y.max()]) + self.radius
        # PERF (Rust): Every patch scans the atlas reach list. Compare a spatial index
        # against this scan at different river densities. Preserve reach order on ties.
        nearby = np.where(
            np.all(
                (np.minimum(self.start, self.end) <= hi)
                & (np.maximum(self.start, self.end) >= lo),
                axis=1,
            )
        )[0]
        best = np.full_like(z, np.inf)
        bed = z.copy()
        water = np.full_like(z, -np.inf)
        for k in nearby:
            pts = self.points(k, epoch)
            bars = self.path(k)[1][epoch][1] if epoch else None
            for index, (a, b) in enumerate(zip(pts, pts[1:])):
                # Evaluate only the part of a rectangular lattice affected by this segment.
                if x.ndim == 2 and y.ndim == 2 and x.shape[0] == y.shape[1] == 1:
                    # PERF (Rust): Axis scans repeat per segment. For uniform grids, test direct
                    # index bounds with inclusive endpoints against this clipping reference.
                    pad = max(a[2], b[2]) * 3 + 1
                    cols = np.flatnonzero(
                        (x[0] >= min(a[0], b[0]) - pad)
                        & (x[0] <= max(a[0], b[0]) + pad)
                    )
                    rows = np.flatnonzero(
                        (y[:, 0] >= min(a[1], b[1]) - pad)
                        & (y[:, 0] <= max(a[1], b[1]) + pad)
                    )
                    if not cols.size or not rows.size:
                        continue
                    sl = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
                    X, Y = x[:, sl[1]], y[sl[0], :]
                else:
                    sl, X, Y = Ellipsis, x, y
                dx, dy = b[:2] - a[:2]
                t = np.clip(
                    ((X - a[0]) * dx + (Y - a[1]) * dy) / (dx * dx + dy * dy), 0, 1
                )
                distance = np.hypot(X - a[0] - t * dx, Y - a[1] - t * dy)
                width, depth, stage, discharge = [
                    s + (e - s) * t for s, e in zip(a[2:], b[2:])
                ]
                q = distance / (width * 0.5)
                use = (q < best[sl]) & (q < 6)
                best[sl][use] = q[use]
                target = (
                    stage
                    - depth * np.maximum(0, 1 - q * q)
                    + 0.07 * np.maximum(0, distance - width * 0.5)
                )
                if bars is not None:
                    signed = q * np.sign(dx * (Y - a[1]) - dy * (X - a[0]))
                    target += bank_shape(
                        signed, bars[index] + t * (bars[index + 1] - bars[index]), depth
                    )
                    # A moving bank cannot fill its abandoned bed beyond the
                    # actual supply. Sample the reach-local deficit on this raster.
                    offsets = self.path(k)[1][epoch][2]
                    coord = 64 + 32 * (
                        signed * 0.5
                        + (offsets[index] + t * (offsets[index + 1] - offsets[index]))
                        / width
                    )
                    deficit = self.corrections[k][epoch]
                    target += interpolate(deficit, coord, index + t)
                profile = target + (z[sl] - target) * smooth((q - 1) / 5)
                bed[sl][use] = profile[use]
                if velocity is not None:
                    # Parabolic section, annual volume converted to m³/s.
                    speed = (
                        discharge / 31557600 / np.maximum(width * depth * 2 / 3, 0.01)
                    )
                    velocity[sl][use] = np.where(
                        distance[use] <= width[use] * 0.5 + bank_margin,
                        np.clip(speed[use], 0, 4),
                        0.0,
                    )
                water[sl][use] = np.where(
                    distance[use] <= width[use] * 0.5 + bank_margin, stage[use], -np.inf
                )
        return bed, water
