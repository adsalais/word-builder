"""Generate offline maps of the flood series and interactive bend sections."""

import io
import base64
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from terrain import Terrain
from migration import FLOODS, history
from bank_cycle import BankCycle, resistance


def raster(z, stage, spacing):
    sy, sx = np.gradient(z, spacing)
    shade = (0.73 + 0.8 * (sy - sx)) / np.sqrt(1 + sx * sx + sy * sy)
    green = np.clip((z - 12) / 64, 0, 1)
    color = np.array([188, 182, 135]) + green[..., None] * np.array([-65, -35, -16])
    rgb = color * np.clip(shade, 0.4, 1.3)[..., None]
    depth = stage - z
    wet = depth > 0
    rgb[wet] = np.array([86, 199, 191]) + np.clip(
        depth[wet, None] / 3, 0, 1
    ) * np.array([-65, -98, -54])
    return Image.fromarray(np.uint8(rgb.clip(0, 255))[::-1])


def encoded(im):
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


def panel():
    page = Image.new("RGB", (1496, 565), "#102536")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    for index, (width, scale) in enumerate(((16000, 32), (4000, 8), (1000, 2))):
        with np.load(f"crues-{width}.npz") as data:
            img = raster(data["z"], data["stage"], scale)
            x = index * 492 + 16
            page.paste(img.resize((480, 480)), (x, 66))
            draw.text(
                (x, 21),
                f"{width // 1000} km   /   maille de {scale} m",
                font=font,
                fill="white",
            )
            draw.rectangle((x + 180, 246, x + 300, 366), outline="white", width=2)
    page.save("vallee.png")


def plot_controls(controls):
    im = Image.new("RGB", (1220, 680), "#102536")
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=21, fill="#d4e4ec", bold=False):
        font = ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size
        )
        draw.text((x, y), value, font=font, fill=fill)

    text(48, 27, "Déplacement du chenal au fil des crues", 33, "#f1f8fb", True)
    text(
        48,
        83,
        "Tronçon 3248   /   Même coupe et mêmes huit crues pour les quatre essais",
        21,
    )
    for h in range(0, 41, 10):
        y = 580 - h * 10
        draw.line((106, y, 825, y), fill="#385568", width=2)
        text(37, y - 12, str(h) + " m", 17)
    for j in range(9):
        text(103 + j * 89, 593, str(j), 18)
    text(363, 626, "Nombre de crues", 19)
    for key, label, tint, level in [
        ("deposits", "Dépôts seuls", "#f4bd69", 144),
        ("fixed", "Résistance fixe", "#bdc6d1", 242),
        ("combined", "Cycle complet", "#5de4cd", 360),
        ("exposure", "Substrat seul", "#c2a1ff", 462),
    ]:
        data = controls[key]["offset_m"]
        pts = [(109 + 89 * k, 580 - 10 * d) for k, d in enumerate(data)]
        draw.line(pts, fill=tint, width=5 if key == "combined" else 3)
        for x, y in pts:
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=tint)
        draw.line((912, level + 13, 943, level + 13), fill=tint, width=5)
        text(961, level, label, 21, tint)
        text(961, level + 31, f"{data[-1]:.1f} m".replace(".", ","), 24, tint, True)
    im.save("cycle-berges.png")


def render(path, cache=None):
    panel()
    w = Terrain(path)
    r = w.reaches
    if cache:
        r.network.load(cache)
    reach = 3248
    limit, frames = r.path(reach)
    k = int(np.abs(frames[-1][2]).argmax())
    p = frames[0][0]
    controls = {}
    for name, mode in [
        ("fixed", False),
        ("deposits", "deposits"),
        ("exposure", "exposure"),
        ("combined", True),
    ]:
        records = []
        _, trial = history(
            w, p, feedback=mode, records=records, inlet=r.network.inlet[reach]
        )
        controls[name] = dict(offset_m=[float(v[2][k]) for v in trial], ledger=records)
    plot_controls(controls)
    Path("cycle-berges.json").write_text(json.dumps(controls, indent=2))
    from refine import interpolate

    hard = 1 - np.clip(
        interpolate(w.data["erodibility"], p[:, 0] / w.h - 0.5, p[:, 1] / w.h - 0.5)
        / 1.7,
        0.04,
        0.96,
    )
    strip = BankCycle(
        p,
        hard,
        interpolate(w.data["mat_fines"], p[:, 0] / w.h - 0.5, p[:, 1] / w.h - 0.5),
    )
    tangent = p[k + 1, :2] - p[k - 1, :2]
    n = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    across = np.linspace(-100, 100, 401)
    coords = p[k, :2] + across[:, None] * n
    x = np.arange(640396, 641396, 2) + 1
    y = np.arange(341516, 342516, 2) + 1
    z = w.sample(x * 1000, y * 1000, 2000, channels=False)["z"]
    stages = []
    maps = []
    for epoch, (points, bar, offset) in enumerate(frames):
        b, s = r.carve(x[None, :], y[:, None], z, epoch=epoch)
        im = raster(b, s, 2)
        maps.append(im)
        # Expose an identical location across epochs, including the dry banks.
        height, _ = r.carve(*coords.T, np.full_like(across, p[k, 4] + 6), epoch=epoch)
        line = points[:, :2]
        length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        if epoch:
            strip.advance(
                offset, bar, FLOODS[epoch - 1], r.network.inlet[reach, epoch - 1]
            )
        hardness = resistance(hard[k], strip.fine[k], strip.gravel[k], strip.exposed[k])
        stages.append(
            dict(
                epoch=epoch,
                offset=float(offset[k]),
                length=length,
                max_offset=float(abs(offset).max()),
                section=np.round(height - p[k, 4], 3).tolist(),
                bounds=float(limit[k]),
                index=k,
                fixed=controls["fixed"]["offset_m"][epoch],
                hardness=np.round(hardness, 4).tolist(),
                width=float(p[k, 2]),
                fine=np.round(strip.fine[k], 4).tolist(),
                gravel=np.round(strip.gravel[k], 4).tolist(),
                ledger=controls["combined"]["ledger"][epoch - 1] if epoch else None,
                flooded_m2=int((b < s).sum() * 4),
            )
        )
    Path("migration.json").write_text(json.dumps(stages, indent=2))

    def uv(q):
        return [(float(u - x[0]) * 0.5, float(y[-1] - v) * 0.5) for u, v in q]

    reference = uv(p[:, :2])
    line = uv(coords[[0, -1]])
    page = Image.new("RGB", (1550, 613), "#102536")
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    for col, j in enumerate((0, 4, 8)):
        left = 12 + col * 513
        im = maps[j].copy()
        d = ImageDraw.Draw(im)
        if j:
            d.line(reference, fill="#ffdc84", width=2)
        d.line(line, fill="white", width=2)
        page.paste(im, (left, 61))
        draw.text(
            (left, 16),
            ("Avant les crues" if not j else f"Après {j} crues"),
            font=font,
            fill="white",
        )
    draw.text(
        (14, 573),
        "1 km × 1 km    /    Jaune · axe initial     Blanc · coupe fixe de 200 m     Écoulement vers le nord ↑",
        font=font,
        fill="#cbdfe8",
    )
    page.save("migration.png")
    data = dict(
        states=stages,
        images=[encoded(im) for im in maps],
        reference=reference,
        line=line,
        floods=FLOODS,
    )
    html = Path(__file__).with_name("migration.html").read_text()
    Path("crues.html").write_text(html.replace("SERIESDATA", json.dumps(data)))


if __name__ == "__main__":
    import sys

    render(*sys.argv[1:])
