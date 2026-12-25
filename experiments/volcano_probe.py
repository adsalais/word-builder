"""Optional arc and mantle-source vents in the coupled regional evolution."""

import contextlib
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from evolution_probe import evolve, X, Y, H, T, INNER, OUT


class Vents:
    def __init__(self, seed, arc=True, hot=True, stationary=False):
        self.seed = seed
        self.arc = arc
        self.hot = hot
        self.stationary = stationary
        self.path = []
        self.log = []
        self.arc_sites = []
        self.guides = {}
        self.total = np.zeros_like(X)

    def events(self, e, g, z):
        self.guides[e] = g
        if e == 1:
            # One intraplate mantle source. Coordinates below are plate-relative.
            rng = np.random.default_rng([self.seed, 912])
            candidates = INNER & (g["interior"] > 9000)
            if not candidates.any():
                candidates = INNER
            row, col = np.unravel_index(
                np.argmax(np.where(candidates, rng.random(z.shape), -1)), z.shape
            )
            self.center = np.array([X[row, col], Y[row, col]])
            self.plate = g["owner"][row, col]
        elif not self.stationary:
            self.center -= 250 * g["motion"][self.plate]
        self.path.append(self.center.copy())
        sites = []
        if self.arc and e in (2, 5):
            valid = INNER & g["arc"]
            for x, y in self.arc_sites:
                valid &= (X - x) ** 2 + (Y - y) ** 2 >= 4000**2
            if valid.any():
                i, j = np.unravel_index(
                    np.argmax(np.where(valid, g["score"], -1)), z.shape
                )
                assert g["owner"][i, j] == g["overriding"][i, j]
                assert not g["continental"][g["descending"][i, j]]
                assert (
                    2500 <= abs(g["offset"][i, j]) <= 3500
                    and g["convergence"][i, j] > 0
                )
                self.arc_sites.append((X[i, j], Y[i, j]))
                sites.append(("arc", X[i, j], Y[i, j], 2000, 180))
        if self.hot and e in (1, 4, 8):
            sites.append(("hot", *self.center, 1100, 125))
        for kind, x, y, radius, peak in sites:
            i, j = int(y // H), int(x // H)
            if kind == "hot":
                assert g["owner"][i, j] == self.plate
            t = np.hypot(X - x, Y - y) / radius
            lava = peak * np.maximum(0, 1 - t) * T
            if kind == "arc":
                lava -= 55 * np.maximum(0, 1 - t / 0.18) * T
            assert np.all(lava >= 0)
            self.total += lava
            self.log.append((kind, e, x, y, z[i, j], lava.sum() * H**2))
            yield i, j, lava


def test_controls():
    g = dict(
        owner=np.zeros_like(X, int),
        interior=X * 0 + 20000,
        arc=np.zeros_like(INNER),
        motion=np.array([[1.0, 0.0]]),
    )
    for stationary in (True, False):
        model = Vents(7, stationary=stationary)
        for e in range(1, 9):
            list(model.events(e, g, X * 0))
        assert [v[0] for v in model.log] == ["hot"] * 3
        assert np.isclose(
            np.linalg.norm(model.path[-1] - model.path[0]), 0 if stationary else 1750
        )
    print(
        "no arc without eligible cells, fixed plate offset 0 m, uniform plate offset 1750 m"
    )


def run(seed):
    model = Vents(seed)
    atlas = {}
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, vents = evolve(seed, use_fetch=True, atlas_data=atlas, volcanism=model)
    baseline = {}
    with contextlib.redirect_stdout(io.StringIO()):
        evolve(
            seed, use_fetch=True, atlas_data=baseline, volcanism=Vents(seed, hot=False)
        )
    dry = ~(atlas["sea"] | atlas["lake"])
    gained = dry & baseline["sea"]
    print(
        seed,
        "hotspot ocean to dry km2 %.2f gained cells on lava %d"
        % (gained.sum() * 0.25, np.count_nonzero(gained & (model.total > 0))),
    )
    assert len(vents) == len(model.log)
    assert np.isclose(sum(row[-1] for row in model.log), model.total.sum() * H**2)
    print(
        "seed",
        seed,
        "epoch source east_km north_km surface_before_m final_m volume_Mm3",
    )
    for kind, e, x, y, z, volume in model.log:
        i, j = int(y // H), int(x // H)
        print(
            e,
            kind,
            "%.3f %.3f %.2f %.2f %.3f"
            % (x / 1000, y / 1000, z, atlas["z"][i, j], volume / 1e6),
        )
    print(
        "arc events",
        len(model.arc_sites),
        "hot track m %.2f" % np.linalg.norm(model.path[-1] - model.path[0]),
    )
    return model, atlas


def chart(rows):
    im = Image.new("RGB", (1410, 865), "#102536")
    d = ImageDraw.Draw(im)

    def label(x, y, t, size=19):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default()
        d.text((x, y), t, font=font, fill="#edf5ee")

    label(32, 18, "Volcanisme   /   Arcs de subduction et point chaud", 30)
    label(
        32,
        69,
        "Rouge   /   Fosse       Orange   /   Arc actif       Triangle   /   Éruption sur arc       Jaune   /   Point chaud",
        20,
    )
    for k, (seed, (model, a)) in enumerate(rows):
        left = 32 + k * 462
        label(left, 121, f"Graine {seed}    •    64 km de côté")
        dy, dx = np.gradient(a["z"], H)
        p = np.clip(0.93 + dy - dx, 0.45, 1.3)[:, :, None] * np.array([115, 147, 111])
        p[a["sea"]] = [25, 69, 99]
        p[a["lake"]] = [76, 167, 199]
        for e in (2, 5):
            g = model.guides[e]
            p[g["trench"]] = [230, 72, 76]
            p[g["arc"]] = [243, 145, 54]
        im.paste(
            Image.fromarray(p[::-1].astype("uint8")).resize(
                (420, 420), Image.Resampling.NEAREST
            ),
            (left, 163),
        )
        for kind, e, x, y, *_ in model.log:
            u = left + x * 420 / 64000
            v = 583 - y * 420 / 64000
            if kind == "arc":
                d.polygon(
                    [(u - 8, v + 6), (u, v - 10), (u + 8, v + 6)],
                    fill="#ff882a",
                    outline="white",
                )
            else:
                d.ellipse((u - 5, v - 5, u + 5, v + 5), fill="#ffe86b")
        label(left, 604, "Détail du point chaud   /   5 × 2 km", 17)
        cx, cy = (model.path[0] + model.path[-1]) / 2
        pts = [
            (left + 210 + (x - cx) * 0.084, 726 - (y - cy) * 0.084)
            for x, y in model.path
        ]
        d.rectangle((left, 642, left + 420, 810), fill="#18394d")
        d.line(pts, fill="#ffe86b", width=3)
        for n in (0, 3, 7):
            x, y = pts[n]
            d.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#ffe86b")
            label(x + 10, y - 12, str(n + 1), 17)
    label(
        32,
        824,
        "Les numéros indiquent les époques des éruptions. Coordonnées relatives à la plaque. Positions des centres, pas des sommets.",
        17,
    )
    im.save(OUT / "volcano.png")


if __name__ == "__main__":
    test_controls()
    chart([(s, run(s)) for s in (7, 42, 137)])
