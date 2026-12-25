"""Paired post-volcanic aging experiments at 256 and 1024 km."""

from landscape_probe import (
    SEED,
    CORE,
    uplift,
    varied,
    cycle,
    cold_cycle,
    snapshot,
    blur,
)
from offline_probe import structure, OUT
from relief_probe import field
import numpy as np


PLATES = 30


def landmasses(seed):
    """Number of large landmasses, one to three, fixed by the seed."""
    return int(np.random.default_rng([seed, 170]).choice([1, 2, 3], p=[0.3, 0.4, 0.3]))


def coarsen(stride, z, rock, x, y, guide):
    """Average heights, keep thin arcs, and pick plate labels by nearest cell."""
    n, m = (v // stride for v in z.shape)

    def blocks(a):
        return a.reshape(n, stride, m, stride)

    out = {}
    for k, v in guide.items():
        if np.shape(v)[:2] != z.shape:
            out[k] = v
        elif k in ("arc", "score"):
            out[k] = blocks(v).max((1, 3))
        else:
            out[k] = v[stride // 2 :: stride, stride // 2 :: stride]
    return *(blocks(v).mean((1, 3)) for v in (z, rock, x, y)), out


def continent(capture=None, *, seed=SEED, cells=512, raw=False, rugged=False, size=None):
    # Sample narrow plate boundaries on the 2 km reference grid, then average.
    # Coarse previews then start from the same continent as the full map.
    h = 1024000 // cells
    stride = max(1, h // 2000)
    width, height = size or (1024000, 1024000)
    core = np.s_[32 * stride : -32 * stride, 32 * stride : -32 * stride]
    x, y = np.meshgrid(
        *(
            (np.arange((side // h + 64) * stride) + 0.5) * (h // stride) - 32 * h
            for side in (width, height)
        )
    )

    def g(k, scale):
        return field(seed, k, x, y, scale)

    # Plate edges are straight. Bend them at every scale down to a few cells,
    # otherwise both coastlines and mountain fronts inherit ruled lines.
    mid, small, fine = (38000, 16000, 6500) if rugged else (17000, 5200, 0)
    xy = np.stack(
        [
            v
            + 52000 * g(k, 247000)
            + mid * g(k + 1, 72000)
            + small * g(k + 2, 23800)
            + (fine * g(k + 3, 10500) if fine else 0)
            for v, k in [(x, 0), (y, 10)]
        ],
        2,
    )
    guide = {}
    crust, _, up, f = structure(
        seed,
        coordinates=xy,
        width=width,
        height=height,
        provinces=PLATES if rugged else 22,
        tectonics=guide,
        landmasses=landmasses(seed) if rugged else None,
    )
    stress = blur(np.maximum(0, up), 5)
    belt = np.clip((stress + 0.9 * blur(stress, 14)) / 32, 0, 1.5)
    phase = blur(np.maximum(0, up), 4) / 16 + 2 * g(61, 52000) + g(62, 26000)
    relief = belt * (
        1100 + 460 * g(63, 95000) + 225 * np.cos(phase) + 105 * np.sin(2.15 * phase)
    )
    z = (
        # Plates decide where the continents lie, noise only shapes them.
        (1.05 if rugged else 0.56) * blur(crust, 6)
        + (380 if rugged else 600) * g(30, 416000)
        + 210 * g(31, 95000)
        + 120 * g(32, 41000)
        + relief
    )
    z += (0.24 + belt) * (
        230 * (0.45 - abs(g(64, 29000)))
        + 95 * (0.45 - abs(g(65, 12500)))
        + 43 * g(66, 6100)
    )
    z -= np.quantile(z[core], 0.4)
    t = np.clip(
        (np.minimum.reduce([x, y, width - x, height - y]) + 60000) / 44000, 0, 1
    )
    z = t * z - 900 * (1 - t)
    rock = np.clip(0.95 + 0.5 * g(68, 36500) + 0.33 * g(83, 14100), 0.2, 1.7)
    g8 = guide[8]
    if stride > 1:
        z, rock, x, y, g8 = coarsen(stride, z, rock, x, y, g8)
    a = dict(x=x, y=y, guide=g8, rock=rock)
    if capture is not None:
        capture.update(x=x, y=y, guide=g8)
    if raw:
        return z, rock, None
    del guide
    initial, layers = cold_cycle(z, a, 8, h)
    return initial, rock, layers


def initial(side):
    if side == 1024:
        return continent()
    z, a = uplift()
    base, layers = varied(z, a)
    rock = np.clip(
        a["rock"]
        + 0.43 * field(SEED, 83, a["x"], a["y"], 4600)
        + 0.20 * field(SEED, 84, a["x"], a["y"], 1800),
        0.19,
        1.8,
    )
    return base, rock, layers


def summarize(a, side):
    from channel_probe import section
    from drainage_probe import YEAR

    h = side * 1000 // 512
    z = a["z"]
    river = a["river"]
    i, j = np.where(river)
    step = a["step"][i, j]
    dy = np.rint(step / 576).astype(int)
    dx = step - dy * 576
    y, x = i + dy, j + dx
    keep = (y >= 0) & (x >= 0) & (x < 512) & (y < 512)
    mouth = np.nonzero(keep & a["sea"][y.clip(0, 511), x.clip(0, 511)])[0]
    k = mouth[a["q"][i[mouth], j[mouth]].argmax()]
    v = (i[k], j[k])
    q = a["q"][v] / YEAR
    slope = np.clip(z[v] / (h * np.hypot(dy[k], dx[k])), 0.0003, 0.08)
    _, depth, width, _ = section(np.asarray(q), slope)
    return (
        z.max(),
        100 * a["sea"].mean(),
        a["lake"].sum() * (h / 1000) ** 2,
        a["area"][v] / 1e6,
        q,
        float(width),
        float(depth),
    )


def view(a, side):
    from landscape_probe import paint

    return paint(a, side * 1000 // 512)


DATES = (0, 10000, 30000, 100000)


def compare(rows):
    from landscape_probe import sheet
    from PIL import Image
    import io
    import base64
    import json

    img, d, label = sheet(1570, 997)
    label(27, 14, "Après le dégel    /    100 000 ans de modèle", 31, bold=True)
    label(
        27,
        67,
        "Même relief de départ sur chaque ligne    •    Nord en haut    •    Niveau marin fixe    •    Aucune nouvelle éruption",
        19,
    )
    assets = {}
    print(
        "side_km year peak_m sea_pct lake_km2 mouth_area_km2 potential_m3s width_m depth_m"
    )
    for row, side in enumerate((1024, 256)):
        y = 114 + row * 438
        label(
            27,
            y,
            f"{side:,} km de côté     /     Maille de {side * 1000 // 512} m".replace(
                ",", " "
            ),
            21,
            "#ffd28d",
            True,
        )
        for k, year in enumerate(DATES):
            x = 27 + k * 385
            a = rows[side, year]
            t = summarize(a, side)
            print(side, year, *("%.3f" % v for v in t))
            panel = view(a, side)
            panel.save(OUT / f"continent-{side}-{year}.png")
            buf = io.BytesIO()
            panel.save(buf, "JPEG", quality=93, subsampling=0)
            assets[f"{side}-{year}"] = [
                "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                f"Sommet {t[0]:.0f} m · Mer {t[1]:.1f} % · Lacs {t[2]:.2f} km²".replace(
                    ".", ","
                ),
            ]
            img.paste(panel.resize((360, 360), Image.Resampling.LANCZOS), (x, y + 40))
            date = "Départ" if not year else f"+{year:,} ans".replace(",", " ")
            label(x, y + 405, date + "    /    " + f"{t[0]:.0f} m", 17)
    img.save(OUT / "continent-time.png")
    html = """<!DOCTYPE html><html lang="fr"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Évolution du continent</title>
<style>body{background:#0d2230;color:#e8f4f3;font:17px/1.5 system-ui;margin:1em auto;max-width:1120px;padding:0 12px}h1{font-size:clamp(22px,3vw,34px);margin:0}select,button{padding:9px 10px;margin:3px;color:#edfaf0;background:#23495e;border:1px solid #6f9faa;border-radius:6px;font:inherit}section{display:flex;flex-wrap:wrap;justify-content:space-between;margin-bottom:12px}article{position:relative;margin:auto;width:min(100%,75vh)}img{display:block;width:100%}#l,#bar,input{position:absolute;inset:0}#bar{border-left:2px solid white;pointer-events:none}input{width:100%;height:100%;margin:0;cursor:ew-resize;opacity:0}article:focus-within{outline:2px solid gold}strong{color:#ffce80}</style>
<h1>Après le dégel · 100 000 ans de modèle</h1>
<p>Déplacez la séparation pour suivre les vallées et le littoral. La mer est en bleu foncé et les lacs en bleu clair. La largeur des cours d’eau est exagérée.</p>
<section><select id="side" aria-label="Région"><option value="1024">1 024 km · maille de 2 km</option><option value="256">256 km · maille de 500 m</option></select>
<select id="a" aria-label="Gauche"></select><button id="solo">Droite seule</button><button id="both">Comparer</button><select id="b" aria-label="Droite"></select></section>
<article><img id="r" alt="Carte de droite"><img id="l" alt="Carte de gauche"><div id="bar"></div><input id="range" type="range" aria-label="Séparation" min="0" max="100" value="50"></article>
<p id="info"></p><p>Les deux régions sont indépendantes. Le temps est indicatif, avec 2 000 ans par cycle numérique. Les lacs sont réévalués séparément à chaque date. Pas de nouveau soulèvement, de volcanisme ni de nouvelle glaciation après le départ.</p>
<script>const maps=ASSETS;
const el=id=>document.getElementById(id),a=el('a'),b=el('b'),s=el('range'),size=el('side');
function move(){el('bar').style.left=s.value+'%';el('l').style.clipPath='inset(0 '+(100-s.value)+'% 0 0)'}
function update(){const left=maps[size.value+'-'+a.value],right=maps[size.value+'-'+b.value];el('l').src=left[0];el('r').src=right[0];el('info').textContent='Gauche · '+left[1]+'    /    Droite · '+right[1];move()}
for(let t of [a,b]){for(let y of [0,10000,30000,100000])t.add(new Option(y?'+'+y.toLocaleString('fr-FR')+' ans':'Départ',y));t.onchange=update}
a.value=0;b.value=100000;size.onchange=update;s.oninput=move;el('solo').onclick=()=>{s.value=0;move()};el('both').onclick=()=>{s.value=50;move()};update()</script></html>"""
    (OUT.parent / "continent.html").write_text(
        html.replace("ASSETS", json.dumps(assets)), encoding="utf8"
    )


def simulate(side):
    """Reuse complete local checkpoints only when code and numerical versions match."""
    import hashlib
    import sys
    import platform

    tag = hashlib.sha256(
        str((np.__version__, sys.version, platform.machine(), side)).encode()
    )
    for file in sorted(OUT.glob("*.py")):
        tag.update(file.name.encode())
        tag.update(file.read_bytes())
    folder = OUT / "checkpoints" / tag.hexdigest()[:20]
    folder.mkdir(exist_ok=True, parents=True)

    def save(path, **values):
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **values)
        tmp.replace(path)

    base = folder / "base.npz"
    if base.exists():
        with np.load(base) as b:
            z, rock = b["z"], b["rock"]
    else:
        z, rock, _ = initial(side)
        save(base, z=z, rock=rock)
    rows = {}
    h = side * 1000 // 512
    for end in range(0, 51, 5):
        path = folder / f"step-{end}.npz"
        if end:
            if path.exists():
                with np.load(path) as b:
                    z = b["z"]
            else:
                for _ in range(5):
                    z = cycle(z, rock, 0, True, h)
                save(path, z=z)
        year = end * 2000
        print(f"{side} km   {year} model years", file=sys.stderr, flush=True)
        if year in DATES:
            shot = folder / f"snapshot-{year}.npz"
            if shot.exists():
                with np.load(shot) as b:
                    rows[side, year] = dict(b)
            else:
                rows[side, year] = snapshot(z, True, spacing=h)
                save(shot, **rows[side, year])
    return rows


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=2) as pool:
        small, big = pool.map(simulate, [256, 1024])
    compare(small | big)
