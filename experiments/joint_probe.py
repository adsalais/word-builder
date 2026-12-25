"""Section actual cliff geometry on the 10 cm sample grid."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from cliff_blocks import blocks
from fractures import envelope


def section(t, y):
    # Convex block. Order edge crossings around their centre.
    v = t.reshape(-1, 3)
    w = t[:, [1, 2, 0]].reshape(-1, 3)
    hit = (v[:, 1] < y) != (w[:, 1] < y)
    if not hit.any():
        return []
    a, b = v[hit], w[hit]
    p = a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
    p = np.unique(p[:, [0, 2]].round(6), axis=0)
    if len(p) < 3:
        return []
    q = p - p.mean(0)
    return p[np.argsort(np.arctan2(q[:, 1], q[:, 0]))]


def probe(site):
    meta = json.loads(Path(f"controle-{site}.json").read_text())
    with np.load(f"sol-{site}.npz") as raw:
        a = {k: raw[k] for k in ("z", "ice", "water", "resistance", "fracture")}
        datum = raw["datum"].item()
        rocks = raw["rocks"]
        pieces = list(blocks(a, raw["center_mm"], datum, meta["seed"]))
        np.testing.assert_array_equal(
            np.unique(raw["rock_refs"]), np.arange(len(rocks))
        )
    # Check the embedded geometry rather than a separate illustration.
    mesh = np.concatenate([t for _, t, _ in pieces]).astype("<f4")
    stop = len(rocks) - sum(
        meta[k] for k in ("wall_triangles", "spur_triangles", "chip_triangles")
    )
    np.testing.assert_array_equal(mesh, rocks[stop - len(mesh) : stop])
    z = a["z"] - datum
    _, cliff = envelope(z, mesh)
    _, gap = envelope(z, rocks)
    valid = (cliff >= 1.8) & (gap >= 1.8)
    # Centre section on a broad overhang near the view. A free column
    # does not guarantee walkability or connectivity to the spawn point.
    best = (-np.inf,)
    bounds = [
        (t[:, :, 0].min(), t[:, :, 0].max(), t[:, :, 1].min(), t[:, :, 1].max(), t)
        for _, t, _ in pieces
    ]
    positions = (np.arange(1025) - 512) * 0.1
    for j in range(312, 713):
        for lft, right in np.flatnonzero(
            np.diff(np.r_[False, valid[j], False])
        ).reshape(-1, 2):
            mid = (lft + right) // 2
            score = (right - lft) - 0.035 * abs(mid - 512) - 0.03 * abs(j - 512)
            # Prefer cuts where the anchoring rock is visible in the same plane.
            x0 = (mid - 512) * 0.1
            y0 = (j - 512) * 0.1
            for xmin, xmax, ymin, ymax, t in bounds:
                if not (xmin < x0 < xmax and ymin < y0 < ymax):
                    continue
                p = section(t, y0)
                if len(p) < 3:
                    continue
                if np.min(p[:, 1] - np.interp(p[:, 0], positions, z[j])) < -0.5:
                    if (
                        p[:, 1].min() < z[j, mid] + cliff[j, mid] + 0.1
                        and p[:, 1].max() > z[j, mid] + cliff[j, mid]
                    ):
                        score += 40
                        break
            score -= 2 * np.ptp(z[j, lft:right])
            if score > best[0]:
                best = (score, j, lft, right)
    if len(best) == 1:
        raise ValueError(f"{site}: no 1.8 m clearance in the section search area")
    _, j, start, end = best
    middle = (start + end) // 2
    xmid = (middle - 512) * 0.1
    y = (j - 512) * 0.1
    level = z[j, middle] + 6
    scale = 23
    img = Image.new("RGB", (1100, 792), "#102437")
    d = ImageDraw.Draw(img)

    def pt(x, h):
        return (550 + (x - xmid) * scale, 409 - (h - level) * scale)

    def label(x, y, t, size=21, color="#e9f4f4"):
        d.text((x, y), t, fill=color, font=ImageFont.truetype("DejaVuSans.ttf", size))

    for k, t, split in pieces:
        p = section(t, y)
        if len(p):
            d.polygon(
                [pt(x, h) for x, h in p],
                fill="#efb16f" if split else "#acbfcc",
                outline="#182d3e",
                width=2,
            )
    ground = [pt((i - 512) * 0.1, v) for i, v in enumerate(z[j])]
    d.polygon(ground + [(ground[-1][0], 2400), (ground[0][0], 2400)], fill="#415a68")
    d.line(ground, fill="#85a6b0", width=2)
    for i in range(start, end):
        d.line(
            (pt((i - 512) * 0.1, z[j, i]), pt((i - 512) * 0.1, z[j, i] + 1.8)),
            fill="#58ecd1",
            width=3,
        )
    d.rectangle((0, 0, 1100, 87), fill="#0b1926")
    label(22, 9, meta["label"] + "   /   coupe est-ouest", 27)
    label(22, 51, "Socle", 19, "#85a6b0")
    label(144, 51, "Blocs", 19, "#acbfcc")
    label(265, 51, "Dalles avec découpe arrière", 19, "#efb16f")
    label(636, 51, "Hauteur libre de 1,8 m", 19, "#58ecd1")
    d.rectangle((0, 742, 1100, 792), fill="#0b1926")
    d.line((23, 768, 23 + 5 * scale, 768), fill="white", width=3)
    label(150, 754, "5 m")
    label(434, 754, "Coupe à l’échelle   ·   axe nord local  " + f"{y:.1f} m")
    img.save(f"coupe-{site}.png")
    return dict(
        blocks=len(pieces),
        secondary_joints=meta["secondary_joints"],
        projected_free_m2=float(valid.sum() * 0.01),
        section_y_m=y,
        section_x_m=xmid,
        sampled_span_m=(end - start - 1) * 0.1,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sites", nargs="*", default=["faille", "gradin", "sousface"])
    Path("mesures.json").write_text(
        json.dumps({s: probe(s) for s in p.parse_args().sites}, indent=2)
    )
