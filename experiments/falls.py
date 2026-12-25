"""Longitudinal incision experiment, separate from the single storm pass."""

import numpy as np
from terrain import Terrain, geology, interpolate


def profile(world, k, epochs=80, spacing=0.1):
    p = world.reaches.points(k)
    knots = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    s = np.linspace(0, knots[-1], 1 + int(np.ceil(knots[-1] / spacing)))
    x, y, width, depth, stage, q = [np.interp(s, knots, c) for c in p.T]
    flow = q / 31557600
    base = stage - depth
    bed = base.copy()
    folds = interpolate(world.data["folds"], x / world.h - 0.5, y / world.h - 0.5)
    taper = np.clip(np.minimum(s, s[-1] - s) / 200, 0, 1)
    # Prescribed reach ends, incision limited by regional stream power.
    grade = np.maximum(0, (stage[0] - stage[-1]) / s[-1])
    drive = 0.19 * np.minimum(1, np.sqrt(flow / 12)) * min(1, grade / 0.08) * taper
    for _ in range(epochs):
        hard = geology(x, y, bed, folds, world.seed)[0]
        trial = bed - drive * (1 - 0.96 * hard)
        # Backwater control from the next intact sill, no uphill water surface.
        bed = np.maximum.accumulate((trial + depth)[::-1])[::-1] - depth
    speed = np.clip(flow / (width * depth * (2 / 3)), 0.1, 8)
    return s, base, bed, depth, speed, x, y, flow


def detect(s, bed, depth, speed):
    """Require the bottom of a tangential jet to clear the bed until impact."""
    ds = s[1] - s[0]
    water = bed + depth
    candidates = np.where((bed[:-1] - bed[1:]) > ds * 0.15)[0]
    jets = []
    span = int(np.ceil(15 / ds))
    for i in candidates:
        if i < 10 or (jets and s[i] - s[jets[-1][1]] < 1):
            continue
        m = (bed[i] - bed[i - 1]) / ds
        dx = s[i + 1 : i + 1 + span] - s[i]
        t = dx * np.hypot(1, m) / speed[i]
        bottom = bed[i] + m * dx - 4.905 * t * t
        gap = bottom - bed[i + 1 : i + 1 + span]
        hit = np.flatnonzero(bottom <= water[i + 1 : i + 1 + span])
        airborne = np.flatnonzero(bottom > water[i + 1 : i + 1 + span])
        if not len(airborne):
            continue
        end = hit[hit > airborne[0]]
        if not len(end):
            continue
        j = end[0]
        if gap[:j].min() <= 0 or (j - airborne[0]) * ds < 0.6:
            continue
        drop = bed[i] - water[i + j + 1]
        if drop >= 1.5:
            jets.append((int(i), int(i + j + 1), float(drop)))
    return jets


def diagram(s, bed, depth, speed, i, j, q):
    """Equal-scale longitudinal section for an individual free jet."""
    ds = s[1] - s[0]
    m = (bed[i] - bed[i - 1]) / ds
    dx = s[i : j + 1] - s[i]
    lower = bed[i] + m * dx - 4.905 * (dx * np.hypot(1, m) / speed[i]) ** 2
    drop = bed[i] - bed[j] - depth[j]
    scale = min(28, 425 / (drop + 3))

    def pts(x, y):
        return " ".join(
            f"{320 + scale * a:.2f},{149 + scale * (bed[i] - b):.2f}"
            for a, b in zip(x, y)
        )

    x = s - s[i]
    region = (x >= -320 / scale - 0.1) & (x <= 540 / scale + 0.1)
    stream = bed + depth
    below = stream.copy()
    below[i : j + 1] = bed[i : j + 1]
    bank = pts(x[region], bed[region])
    top = pts(x[region], below[region])
    jet = pts(dx, lower) + " " + pts(dx[::-1], lower[::-1] + depth[i])
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="860" height="650" viewBox="0 0 860 650">
<rect width="860" height="650" fill="#112639"/>
<g font-family="DejaVu Sans,sans-serif" fill="#eef6f8">
<text x="35" y="40" font-size="24">Cascade potentielle · profil longitudinal</text>
<text x="35" y="68" font-size="15">Tronçon 9308 · abscisse {s[i]:.1f} m · débit {q:.1f} m³/s</text>
<polygon points="0,650 {top} 860,650" fill="#459bbc"/>
<polygon points="0,650 {bank} 860,650" fill="#786454"/>
<polyline points="{bank}" fill="none" stroke="#e0b78c" stroke-width="2"/>
<polygon points="{jet}" fill="#9de9f9" stroke="#daf7ff" stroke-width="1.5"/>
<path d="M325 149 H617 M{320 + scale * dx[-1]} {149 + scale * drop} H617 M603 149 V{149 + scale * drop}" stroke="#c3d5de" fill="none" stroke-dasharray="5 4"/>
<text x="620" y="{149 + scale * drop / 2}" font-size="25">{drop:.1f} m</text>
<text x="620" y="{178 + scale * drop / 2}" font-size="15">de dénivelé</text>
<path d="M35 589 h{scale * 5}" stroke="white" stroke-width="4"/>
<text x="35" y="577" font-size="16">5 m</text>
<text x="35" y="627" font-size="14">Échelle identique sur les deux axes · jet balistique simplifié · 250 étapes d’incision</text></g></svg>"""


def run(path):
    import json
    from pathlib import Path

    w = Terrain(path)
    reports = []
    for k in (1261, 1213, 6429, 1497, 1752, 6455, 9308, 7979, 3208):
        for epochs, spacing in [(0, 0.1), (80, 0.1), (250, 0.1)] + (
            [(250, 0.2), (250, 0.05)] if k == 9308 else []
        ):
            s, base, bed, d, v, x, y, q = profile(w, k, epochs, spacing)
            events = []
            for i, j, h in detect(s, bed, d, v):
                events.append(
                    dict(
                        distance_m=s[i],
                        x_m=x[i],
                        y_m=y[i],
                        drop_m=h,
                        span_m=s[j] - s[i],
                        discharge_m3_s=q[i],
                        speed_m_s=v[i],
                        taper_zone=bool(min(s[i], s[-1] - s[i]) < 200),
                    )
                )
                if k == 9308 and spacing == 0.1 and not events[-1]["taper_zone"]:
                    Path("cascade.svg").write_text(diagram(s, bed, d, v, i, j, q[i]))
            reports.append(dict(reach=k, epochs=epochs, spacing_m=spacing, jets=events))
    Path("cascades.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
