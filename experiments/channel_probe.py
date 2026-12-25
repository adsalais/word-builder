"""Experimental subcell river sections. SI units except stored annual runoff."""

from drainage_probe import YEAR, paths, OUT, sheet
import numpy as np


def capacity(b, h, s, n, m):
    area = h * (b + m * h)
    perimeter = b + 2 * h * np.hypot(1, m)
    return area * (area / perimeter) ** (2 / 3) * np.sqrt(s) / n


def section(q, s, n=0.045, m=1.5):
    # Bottom-width closure is a game preset, not a measured regional law.
    b = 0.12 + 2.6 * np.sqrt(q)
    lo = np.zeros_like(q)
    hi = np.ones_like(q) * 20
    assert (capacity(b, hi, s, n, m) > q).all()
    for _ in range(60):
        h = (lo + hi) / 2
        below = capacity(b, h, s, n, m) < q
        lo = np.where(below, h, lo)
        hi = np.where(below, hi, h)
    h = (lo + hi) / 2
    assert np.allclose(capacity(b, h, s, n, m), q, rtol=1e-10, atol=1e-14)
    return b, h, b + 2 * m * h, q / (h * (b + m * h))


def build(a):
    nxt, prev, lines = paths(a)
    cells = sorted(nxt)
    indices = tuple(np.array(cells).T)
    q = a["q"][indices] / YEAR
    z = a["z"]

    def length(i, j):
        return np.linalg.norm(
            (np.array(j) - i)[::-1] * a.get("spacing", 125)
            + a["offset_xy_m"][j]
            - a["offset_xy_m"][i]
        )

    # Estimate reach grade over up to four downstream edges. Stop at a boundary.
    slope = []
    for i in cells:
        j = i
        distance = 0.0
        for _ in range(4):
            k = nxt[j]
            if k not in nxt:
                break
            distance += length(j, k)
            j = k
        if not distance and i in prev:
            k = max(prev[i], key=lambda t: a["q"][t])
            slope.append((z[k] - z[i]) / length(k, i))
        elif distance:
            slope.append((z[i] - z[j]) / distance)
        else:
            k = nxt[i]
            if min(k) >= 0 and max(k) < len(z):
                out = 0 if a["sea"][k] else z[k] + a["depth"][k]
                slope.append(max(0, (z[i] - out) / length(i, k)))
            else:
                slope.append(0.003)
    s = np.clip(slope, 0.0003, 0.08)
    b, h, w, v = section(q, s)
    stage = z[indices]
    # One shared elevation per node, including confluences. Retain naturally deep pools.
    out = dict(
        discharge_m3s=q,
        slope=s,
        bottom_width_m=b,
        depth_m=h,
        width_m=w,
        velocity_ms=v,
        stage_m=stage,
        bed_m=stage - h,
    )
    result = {}
    for key, vals in out.items():
        field = np.zeros_like(z)
        field[indices] = vals
        result[key] = field
    result.update(river=a["river"], step=a["step"], offset_xy_m=a["offset_xy_m"])
    for i, j in nxt.items():
        if j in nxt:
            assert (
                z[i] > z[j]
                and result["discharge_m3s"][j] >= result["discharge_m3s"][i] - 1e-10
            )
    for j, inlets in prev.items():
        assert (
            sum(result["discharge_m3s"][i] for i in inlets)
            <= result["discharge_m3s"][j] + 1e-10
        )
    return result


def profile(x, b, h):
    return np.maximum(0, np.abs(x) - b / 2) / 1.5 - h


def sample(a, c):
    nxt, prev, lines = paths(a)
    line = max(lines, key=lambda path: sum(len(prev.get(v, [])) > 1 for v in path))
    assert a["sea"][nxt[line[-1]]]
    ix = tuple(np.array(line).T)
    xy = (np.array(line)[:, ::-1] + 0.5) * 125 + c["offset_xy_m"][ix]
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    stations = [
        0,
        *[k for k, v in enumerate(line) if len(prev.get(v, [])) > 1],
        len(line) - 1,
    ]
    print("station km discharge_m3s width_m depth_m speed_ms")
    for k in stations:
        print(
            k,
            "%.3f %.4f %.3f %.3f %.3f"
            % (
                dist[k] / 1000,
                *[
                    c[key][line[k]]
                    for key in ("discharge_m3s", "width_m", "depth_m", "velocity_ms")
                ],
            ),
        )
    # Three channel-local strips. Reconstruct in world space with the centerline
    # and normals, without rasterizing the entire region at player resolution.
    selected = [0, stations[1], stations[-1]]
    axis = np.arange(501) * 0.1
    along = np.stack([axis, axis + dist[selected[1]] - 25, axis + dist[-1] - 50])
    across = np.arange(-60, 61) * 0.1
    widths = np.interp(along, dist, c["bottom_width_m"][ix])
    depths = np.interp(along, dist, c["depth_m"][ix])
    water = np.interp(along, dist, c["stage_m"][ix])
    bed = water[:, :, None] + profile(across, widths[:, :, None], depths[:, :, None])
    assert np.allclose(water - bed[:, :, 60], depths) and np.all(
        np.diff(water, axis=1) < 0
    )
    assert np.all(bed[:, :, [0, -1]] > water[:, :, None])
    center = np.stack([np.interp(along, dist, t) for t in xy.T], -1)
    np.savez_compressed(
        OUT / "river-strips.npz",
        center_xy_m=center,
        along_m=along,
        across_m=across,
        bed_m=bed,
        water_m=water,
    )
    return line, selected


def main():
    for seed in (7, 42, 137):
        a = dict(np.load(OUT / f"drainage-{seed}.npz"))
        c = build(a)
        np.savez_compressed(OUT / f"channels-{seed}.npz", **c)
        print(seed, "segments", a["river"].sum())
        for key in ("width_m", "depth_m", "velocity_ms"):
            print(
                key,
                "p50 p95 max %.4f %.4f %.4f"
                % tuple(np.percentile(c[key][a["river"]], [50, 95, 100])),
            )
    line, selected = sample(a, c)
    return c, line, selected


def chart(c, line, selected):
    im, d, label = sheet(1240, 805)
    label(32, 18, "Du versant à la mer   /   Largeur et profondeur", 31, bold=True)
    label(
        32,
        70,
        "Région 137    •    Coupes à la même échelle    •    Hauteur amplifiée × 2    •    Débit potentiel moyen",
        19,
    )
    for k, (index, name) in enumerate(
        zip(
            selected,
            [
                "En amont du tronçon",
                "Après la première confluence",
                "Dernière cellule avant la mer",
            ],
        )
    ):
        v = line[index]
        y = 160 + 194 * k
        q, b, h, w = [
            c[key][v]
            for key in ("discharge_m3s", "bottom_width_m", "depth_m", "width_m")
        ]
        label(32, y - 23, name, 19, "#ffce80", True)
        label(32, y + 13, ("Débit    %.2f m³/s" % q).replace(".", ","), 18)
        label(32, y + 44, ("Largeur    %.2f m" % w).replace(".", ","), 18)
        label(32, y + 75, "Profondeur    %.0f cm" % (100 * h), 18)
        d.rectangle((406, y - 44, 1190, y + 135), fill="#1a3747")
        scale = 183
        x = 798
        bx = scale * b / 2
        wx = scale * w / 2
        bottom = y + scale * h * 2
        outer = wx + 33
        d.polygon(
            [
                (406, y - 44),
                (x - outer, y - 44),
                (x - bx, bottom),
                (x + bx, bottom),
                (x + outer, y - 44),
                (1190, y - 44),
                (1190, y + 135),
                (406, y + 135),
            ],
            fill="#99765b",
        )
        d.polygon(
            [(x - wx, y), (x - bx, bottom), (x + bx, bottom), (x + wx, y)],
            fill="#288db2",
        )
        d.line((x - wx, y, x + wx, y), fill="#9cedfc", width=3)
        d.line((x - wx, y - 16, x + wx, y - 16), fill="white", width=2)
        for t in (x - wx, x + wx):
            d.line((t, y - 22, t, y - 10), fill="white", width=2)
    label(
        32,
        716,
        "Les profils sont calculés par la formule de Manning avec une section trapézoïdale et une rugosité constante.",
        18,
    )
    label(
        32,
        752,
        "Ces dimensions servent au terrain du jeu. Elles ne décrivent ni une crue ni une mesure de terrain.",
        18,
    )
    im.save(OUT / "river-sections.png")


if __name__ == "__main__":
    chart(*main())
