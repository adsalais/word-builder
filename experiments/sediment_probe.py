"""Bake the compact graph ledger and inspect per-class transport offline."""

import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from terrain import Terrain


def verify(net):
    if not net.done.all():
        raise ValueError("unresolved network")
    terminal = np.zeros_like(net.export)
    confluences = 0
    mouths = 0
    for k, (target, _, kind) in enumerate(net.links):
        expected = np.zeros_like(net.inlet[k])
        for parent in net.parents[k]:
            expected += net.export[parent] - net.trap[parent]
        np.testing.assert_array_equal(expected, net.inlet[k])
        confluences += len(net.parents[k]) > 1
        if target is None:
            terminal[k] = net.export[k] - net.trap[k]
            mouths += kind == "sea"
    delta = np.diff(net.stock, axis=1, prepend=0.0)
    local = net.inlet + net.fresh - net.export - delta
    if np.max(abs(local), initial=0) > 1.0e-6:
        raise ArithmeticError("reach budget failed")
    residual = (net.fresh - delta - net.trap - terminal).sum(axis=0)
    if np.max(abs(residual)) > 1.0e-5:
        raise ArithmeticError("global sediment budget failed")

    def grains(a):
        return dict(fines=float(a[0]), gravel=float(a[1]))

    def report(s):
        return {
            key: grains(a[:, s].sum((0, 1)))
            for key, a in [
                ("new_erosion", net.fresh),
                ("net_storage", delta),
                ("lakes", net.trap),
                ("outlets", terminal),
            ]
        }

    return dict(
        reaches=len(net.links),
        confluences=confluences,
        mouths=mouths,
        lake_paths=sum(n > 0 for _, n, _ in net.links),
        max_residual_m3=float(abs(residual).max()),
        total_m3=report(slice(None)),
        events_m3=[report(slice(i, i + 1)) for i in range(net.stock.shape[1])],
    )


def background(w):
    a = w.data
    z = a["z"]
    y, x = np.gradient(z / w.h)
    brightness = np.clip(0.76 + 1.6 * (y - x), 0.36, 1.35)
    rgb = np.array([71, 104, 97]) + np.clip(z / 3000, 0, 1)[..., None] * np.array(
        [104, 58, 56]
    )
    rgb *= brightness[..., None]
    rgb[a["sea"]] = [13, 34, 52]
    rgb[a["lake"]] = [102, 174, 197]
    return Image.fromarray(rgb[::-1].clip(0, 255).astype("u1")).resize((1440, 1440))


def encode(blob):
    return base64.b64encode(blob).decode()


def viewer(w, report):
    r = w.reaches
    net = r.network
    bg = background(w)
    buf = io.BytesIO()
    bg.save(buf, format="PNG")
    size = w.n * w.h
    line = np.stack([r.original(k)[:, :2] for k in range(len(r.ids))]) / size
    line[:, :, 1] = 1 - line[:, :, 1]
    flows = net.export.sum(axis=(1, 2))
    order = np.argsort(flows, kind="stable")
    levels = [10, 100, 1000, 10000]
    palette = ["#618792", "#7cbfc9", "#65e8d2", "#ffd37b", "#ff9261"]
    data = dict(
        bg=encode(buf.getvalue()),
        points=encode(line.astype("<f4").tobytes()),
        graph=net.links,
        start=max(
            (k for k, p in enumerate(net.parents) if len(p) > 1),
            key=lambda k: net.inlet[k].sum(),
            default=int(order[-1]),
        ),
        palette=palette,
        levels=levels,
        summary=report,
        values=encode(
            np.stack([net.inlet, net.fresh, net.stock, net.export, net.trap], axis=2)
            .astype("<f8")
            .tobytes()
        ),
    )
    html = Path(__file__).with_name("sediments.template.html").read_text()
    Path("sediments.html").write_text(html.replace("NETDATA", json.dumps(data)))
    draw = ImageDraw.Draw(bg)
    for k in order:
        level = int(np.searchsorted(levels, flows[k]))
        draw.line(
            [tuple(p) for p in (line[k] * 1440)],
            fill=palette[level],
            width=(1, 1, 2, 3, 4)[level],
        )
    result = Image.new("RGB", (1440, 1600), "#0d2234")
    result.paste(bg, (0, 84))
    draw = ImageDraw.Draw(result)
    font = ImageFont.truetype("DejaVuSans.ttf", 26)
    draw.text(
        (34, 20),
        "Transport sédimentaire   /   8 crues   ·   volume sortant par tronçon",
        font=ImageFont.truetype("DejaVuSans-Bold.ttf", 34),
        fill="#e8f4f4",
    )
    for i, desc in enumerate(
        ("≤ 10 m³", "10 à 100 m³", "100 à 1 000 m³", "1 000 à 10 000 m³", "> 10 000 m³")
    ):
        start = (28, 245, 485, 773, 1140)[i]
        draw.line((start, 1558, start + 28, 1558), fill=palette[i], width=9)
        draw.text((start + 40, 1540), desc, font=font, fill="#dce6e9")
    result.save("sediments.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas")
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    w = Terrain(args.atlas)
    net = w.reaches.network
    if args.reuse:
        net.load("sediments.npz")
    else:
        net.resolve()
        net.save("sediments.npz")
    stats = verify(net)
    Path("bilan-sediments.json").write_text(json.dumps(stats, indent=2))
    viewer(w, stats)
