"""Coupled volcanic trials. The shelf is a controlled moving-source experiment."""

import io
import contextlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from volcano_probe import Vents
from glacier import Ice, shift
from evolution_probe import X, Y, H, OUT, evolve
from offline_probe import route


def flow(z, lava, passes, spacing=H):
    # Relax only the current molten pulse, with a yield slope before freezing.
    v = lava.copy()
    for _ in range(passes):
        top = z + v
        flux = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if not (i or j):
                    continue
                valid = shift(np.ones_like(z), -i, -j)
                d = (
                    np.maximum(
                        0, top - shift(top, -i, -j) - 0.055 * spacing * np.hypot(i, j)
                    )
                    * valid
                    / 16
                )
                flux.append((i, j, d))
        total = sum(d for i, j, d in flux)
        scale = np.minimum(1, v / np.maximum(total, 1e-12))
        v = np.maximum(0, v - total * scale) + sum(
            shift(d * scale, i, j) for i, j, d in flux
        )
    assert np.isclose(v.sum(), lava.sum(), rtol=1e-11) and v.min() >= 0
    return v


def shelf(initial, history, guide):
    guide.update({e: {} for e in range(1, 25)})
    return np.full_like(initial, -55), [(np.zeros_like(X), np.zeros_like(X))] * 24


class World(Vents):
    def __init__(self, seed, chain=False):
        super().__init__(seed)
        self.chain = chain
        self.pulses = []
        self.remaining = []
        self.frames = []
        self.recorded = np.zeros_like(X)
        self.drop = np.zeros_like(X)

    def displacement(self, e):
        if not self.chain and e == 5 and self.arc_sites:
            x, y = self.arc_sites[0]
            self.drop = (
                -350 * np.maximum(0, 1 - ((X - x) ** 2 + (Y - y) ** 2) / 1250**2) ** 2
            )
            return self.drop
        return np.zeros_like(X)

    def events(self, e, g, z):
        sites = []
        if e == 5 and not self.chain:
            self.before_arc = z.copy()
        if self.chain:
            if e in (1, 8, 15, 22):
                n = (e - 1) // 7
                if self.chain == "reverse":
                    n = 3 - n
                sites.append(("chain", 48 + 10 * n, 22 + 26 * n, 4000, 510, 14))
        else:
            for i, j, _ in super().events(e, g, z):
                if e in (2, 5):
                    sites.append(("arc", i, j, 3000, 310, 4))
                else:
                    sites.append(("hot", i, j, 1900, 205, 10))
            if e in (3, 4) and self.arc_sites:
                x, y = self.arc_sites[0]
                sites.append(("arc", int(y // H), int(x // H), 3000, 310, 4))
        for kind, i, j, r, h, n in sites:
            dist = np.hypot(X - X[i, j], Y - Y[i, j])
            lava = h * np.maximum(0, 1 - dist / r)
            v = flow(z, lava, n)
            self.pulses.append((e, kind, i, j, v))
            self.remaining.append(v.copy())
            self.recorded += v
            yield i, j, v
            z = z + v

    def observe(self, e, z, layer):
        # Remove from the youngest surviving flow first.
        loss = self.recorded - layer
        assert loss.min() > -1e-7
        for rem in reversed(self.remaining):
            take = np.minimum(rem, np.maximum(0, loss))
            rem -= take
            loss -= take
        self.recorded = layer.copy()
        assert np.allclose(sum(self.remaining), layer, atol=1e-7)
        self.frames.append((z.copy(), layer.copy()))


def simulate(seed, ice_on=True, chain=False):
    model = World(seed, chain)
    ice = Ice(X.shape, H) if ice_on else None
    a = {}
    with contextlib.redirect_stdout(io.StringIO()):
        _, totals, _ = evolve(
            seed,
            use_fetch=True,
            atlas_data=a,
            ice_model=ice,
            volcanism=model,
            observe_epoch=model.observe,
            scenario=shelf if chain else None,
        )
    a.update(model=model, ice=ice)
    print(
        seed,
        "chain" if chain else "ice" if ice_on else "warm",
        "peak %.2f km2 dry lake river_cells export_Mm3 %.2f %.2f %d %.3f"
        % (
            a["z"].max(),
            (~(a["sea"] | a["lake"])).sum() / 4,
            a["lake"].sum() / 4,
            a["river"].sum(),
            totals[4] / 4,
        ),
    )
    print(
        "lateral spread beyond initial footprint Mm3 %.3f"
        % sum(
            v[
                np.hypot(X - X[i, j], Y - Y[i, j])
                >= (4000 if chain else 3000 if kind == "arc" else 1900)
            ].sum()
            / 4
            for _, kind, i, j, v in model.pulses
        )
    )
    if chain:
        assert len(model.pulses) == 4
        for (e, _, i, j, v), rem in zip(model.pulses, model.remaining):
            local = np.hypot(X - X[i, j], Y - Y[i, j]) < 6000
            print(
                "age %d peak %.2f loss_Mm3 %.3f land_km2 %.2f"
                % (
                    (25 - e) * 200,
                    a["z"][local].max(),
                    (v - rem).sum() / 4,
                    (local & ~(a["sea"] | a["lake"])).sum() / 4,
                )
            )
    else:
        mask = model.drop < 0
        for e in (4, 5, 8):
            z = model.frames[e - 1][0]
            _, lake, _, _, depth = route(z)
            print(
                "epoch %d flooded caldera_km2 depth_m %.2f %.2f"
                % (e, (mask & lake).sum() / 4, depth[mask].max())
            )
        print(
            "arc center epochs",
            " ".join(
                "%.1f" % z[np.unravel_index(model.drop.argmin(), X.shape)]
                for z, _ in model.frames
            ),
            "lake_km2 %.2f" % (np.sum(mask & a["lake"]) / 4),
        )
    return a


def compare(seed):
    a = simulate(seed)
    b = simulate(seed, False)
    m = a["model"]
    assert [p[:4] for p in m.pulses] == [p[:4] for p in b["model"].pulses]
    mask = sum(p[-1] for p in m.pulses) > 0
    ice = a["ice"]
    assert np.isclose(ice.ledger[0], ice.ledger[1:].sum())
    print(
        "volcanic area ice_wear_max_m %.3f wear_Mm3 %.3f final_ice_max_m %.2f paired_mean_dz_m %.3f"
        % (
            ice.wear[mask].max(),
            ice.wear[mask].sum() / 4,
            ice.ice.max(),
            (a["z"] - b["z"])[mask].mean(),
        )
    )
    return a, b


def checks(a):
    m = a["model"]
    if m.chain:
        losses = []
        for (e, _, i, j, v), rem in zip(m.pulses, m.remaining):
            dry = (~(a["lake"] | a["sea"])) & (
                np.hypot(X - X[i, j], Y - Y[i, j]) < 6000
            )
            gained = dry & (a["z"] - a["stock"] <= 0)
            losses.append((v - rem).sum())
            print(
                "chain epoch", e, "dry over submerged bed km2 %.2f" % (gained.sum() / 4)
            )
        assert np.all(np.diff(losses) < 0)
    else:
        mask = m.drop < 0
        # The second arc is at least 4 km away. Evaluate the immediate
        # collapse before emplacing it, using the epoch's tectonic increment.
        z = m.before_arc
        for name, surface in [("before", z - m.drop), ("after", z)]:
            _, lake, _, _, dep = route(surface)
            print(
                name,
                "collapse ponding potential km2 %.2f depth_m %.2f"
                % ((lake & mask).sum() / 4, dep[mask].max()),
            )
        assert len(m.pulses) == 7
        assert np.allclose(sum(m.remaining), a["layers"][0])


def generate():
    data = {}
    for seed in (7, 42, 137):
        a, b = compare(seed)
        checks(a)
        data[seed] = a, b
    for direction in ("forward", "reverse"):
        print(direction)
        a = simulate(7, False, direction)
        checks(a)
        data[direction] = a
    return data


def atlas(a, key):
    m = a["model"]
    # Preserve separate event layers even where younger lava buries older flows.
    path = OUT / f"volcanic-{key}.npz"
    np.savez_compressed(
        path,
        spacing_m=H,
        surface_m=a["z"],
        loose_m=a["stock"],
        sea=a["sea"],
        lake=a["lake"],
        river=a["river"],
        collapse_m=m.drop,
        origin=[p[1] for p in m.pulses],
        material=["basalt"] * len(m.pulses),
        age_years=[(len(m.frames) + 1 - p[0]) * 200 for p in m.pulses],
        vent_row_col=[p[2:4] for p in m.pulses],
        emplaced_m=[p[4] for p in m.pulses],
        intact_m=m.remaining,
        ice_wear_m=a["ice"].wear if a["ice"] else np.zeros_like(X),
    )
    with np.load(path, allow_pickle=False) as data:
        assert np.allclose(data["intact_m"].sum(axis=0), a["layers"][0])


def sheet(w, h):
    im = Image.new("RGB", (w, h), "#0d2230")
    d = ImageDraw.Draw(im)

    def label(x, y, t, size=20, col="#ebf3ee", bold=False):
        try:
            font = ImageFont.truetype(
                "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
            )
        except OSError:
            font = ImageFont.load_default()
        d.text((x, y), t, font=font, fill=col)

    return im, d, label


def terrain(a, box, size, wear=False):
    from offline_probe import color

    z = a["z"]
    sea, lake, _, rec, _ = route(z)
    y, x, ny, nx = box
    r = np.s_[y : y + ny, x : x + nx]
    w, h = size

    def enlarged(field):
        return np.asarray(
            Image.fromarray(field[r][::-1].astype("f")).resize(
                size, Image.Resampling.BICUBIC
            )
        )

    v = enlarged(z)
    dy, dx = np.gradient(v, ny * H / h, nx * H / w)
    shade = np.clip(0.96 - 0.4 * (dx + dy) / np.sqrt(0.015 + dx**2 + dy**2), 0.49, 1.34)
    land = color(
        v,
        [0, 100, 300, 550, 850, 1150, 1550],
        [
            (92, 150, 117),
            (148, 179, 106),
            (210, 190, 126),
            (188, 144, 90),
            (147, 103, 87),
            (190, 170, 152),
            (251, 243, 229),
        ],
    )
    if wear:
        land = color(
            enlarged(a["ice"].wear),
            [0, 5, 20, 50],
            [(56, 73, 86), (55, 142, 163), (134, 225, 230), (253, 249, 193)],
        )
    ocean = color(v, [-400, -55, 0], [(13, 43, 69), (21, 80, 112), (70, 166, 172)])
    rgb = np.where((enlarged(sea) > 0.5)[:, :, None], ocean, land * shade[:, :, None])
    rgb[enlarged(lake) > 0.5] = [58, 169, 216]
    im = Image.fromarray(rgb.clip(0, 255).astype("uint8"))
    if "river" in a and not wear:
        d = ImageDraw.Draw(im)

        def xy(k):
            return ((k % 128 - x + 0.5) * w / nx, h - (k // 128 - y + 0.5) * h / ny)

        for k in np.flatnonzero(a["river"] & (a["q"] > 0)):
            if rec[k] >= 0:
                d.line([xy(k), xy(rec[k])], fill="#20658b", width=2)
    return im


def plot(data):
    gold = "#ffce80"
    im, d, label = sheet(1470, 690)
    label(
        30, 18, "01    /    Trois régions après le retrait des glaciers", 31, bold=True
    )
    label(
        30,
        70,
        "64 × 64 km par carte    •    Nord en haut    •    Maille de 500 m    •    1 600 ans simulés    •    Même échelle de couleurs",
        20,
    )
    for k, key in enumerate((7, 42, 137)):
        a, b = data[key]
        x = 30 + k * 480
        label(x, 121, f"Graine {key}     /     Sommet à {a['z'].max():.0f} m", 21, gold)
        im.paste(terrain(a, (0, 0, 128, 128), (450, 450)), (x, 163))
        for _, kind, i, j, _ in a["model"].pulses:
            u = x + (j + 0.5) * 450 / 128
            v = 613 - (i + 0.5) * 450 / 128
            if kind == "arc":
                d.polygon(
                    [(u, v - 9), (u - 8, v + 6), (u + 8, v + 6)],
                    fill="#ff7447",
                    outline="black",
                )
            else:
                d.ellipse((u - 5, v - 5, u + 5, v + 5), fill="#ffe171", outline="black")
    label(
        30,
        638,
        "Triangles orange   /   Arcs de subduction         Points jaunes   /   Point chaud         Bleu clair   /   Lacs         Traits bleus   /   Rivières",
        19,
    )
    im.save(OUT / "volcanic-regions.png")
    a, b = data[137]
    m = a["model"]
    i, j = np.unravel_index(m.drop.argmin(), X.shape)
    im, d, label = sheet(1320, 850)
    label(30, 18, "02    /    Vie du premier volcan de l’arc", 31, bold=True)
    label(
        30,
        69,
        "Graine 137    •    Chaque vue couvre 12,5 km de côté    •    Le centre du volcan reste au milieu du cadre",
        20,
    )
    for k, (t, title) in enumerate(
        [
            (3, "Après trois éruptions"),
            (4, "Après effondrement"),
            (7, "Après le dégel"),
            (7, "Abrasion glaciaire"),
        ]
    ):
        x = 30 + 320 * k
        label(x, 121, title, 19, gold)
        view = dict(z=m.frames[t][0], ice=a["ice"])
        im.paste(terrain(view, (i - 12, j - 12, 25, 25), (300, 300), k == 3), (x, 162))
        label(
            x,
            474,
            f"An {(t + 1) * 200}    /    Centre à {view['z'][i, j]:.0f} m"
            if k < 3
            else "Gris  0 m   •   Crème  50 m",
            17,
        )
    label(30, 537, "Coupe ouest–est passant par le centre", 21, bold=True)
    for level in (0, 500, 1000, 1500):
        y = 746 - level * 0.095
        d.line((120, y, 930, y), fill="#41545f")
        label(30, y - 11, f"{level} m", 16)
    for n, (t, col) in enumerate(((3, gold), (4, "#ff8368"), (7, "#80e5f2"))):
        vals = m.frames[t][0][i, j - 12 : j + 13]
        d.line(
            [(120 + 810 * q / 24, 746 - v * 0.095) for q, v in enumerate(vals)],
            fill=col,
            width=3,
        )
        label(980, 600 + 40 * n, f"An {(t + 1) * 200}", 20, col)
    label(120, 810, "−6 km", 16)
    label(509, 810, "0 km", 16)
    label(890, 810, "6 km", 16)
    im.save(OUT / "volcanic-life.png")
    a = data["forward"]
    im, d, label = sheet(1320, 825)
    label(30, 18, "03    /    Même apport de lave, quatre âges", 31, bold=True)
    label(
        30,
        72,
        "Fond marin uniforme à −55 m    •    Trajectoire imposée    •    4 800 ans simulés    •    Vue de 56 × 28 km",
        20,
    )
    im.paste(terrain(a, (33, 6, 56, 112), (1260, 630)), (30, 122))
    for (e, _, i, j, v), rem in zip(a["model"].pulses, a["model"].remaining):
        x = 30 + (j - 6 + 0.5) * 11.25
        y = 752 - (i - 33 + 0.5) * 11.25
        label(
            x - 98,
            min(y + 102, 685),
            f"{(25 - e) * 200:,} ans".replace(",", " "),
            22,
            gold,
            True,
        )
        label(x - 98, min(y + 134, 717), f"{(v - rem).sum() / 4:.0f} Mm³ érodés", 18)
    label(
        30,
        775,
        "Les volumes indiquent le basalte retiré de chaque édifice. Les sédiments peuvent se redéposer sur le littoral.",
        19,
    )
    im.save(OUT / "volcanic-chain.png")
    for key in (7, 42, 137):
        atlas(data[key][0], key)
    atlas(a, "chain")


if __name__ == "__main__":
    plot(generate())
