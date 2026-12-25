"""Aging control and staggered uplift on a sea-bounded 1024 km map."""

import numpy as np
from continent_probe import PLATES, continent, CORE, SEED, OUT, cycle, snapshot, blur
from relief_probe import field
from landscape_probe import paint, sheet
from PIL import Image

H = 2000
SIDE = 1024000
STRAIT = 200.0  # metres of water that keep a bay open for the whole run
MARGIN = 16000  # metres of guaranteed ocean inside each edge


def ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def spread_from(seeds, open_cells):
    """Label open cells by the first seed group to reach them. 0 is unreached."""
    n = open_cells.shape[1]
    free = open_cells.ravel().tolist()
    label = [0] * len(free)
    queue = []
    for k, seed in enumerate(seeds, 1):
        for i in np.flatnonzero(seed & open_cells).tolist():
            if free[i]:
                free[i] = False
                label[i] = k
                queue.append(i)
    for i in queue:
        for k in (i - n - 1, i - n, i - n + 1, i - 1, i + 1, i + n - 1, i + n, i + n + 1):
            if 0 <= k < len(free) and free[k]:
                free[k] = False
                label[k] = label[i]
                queue.append(k)
    return np.array(label).reshape(open_cells.shape)


def ocean(z, sill=0.0):
    """Cells below zero connected to the map edge. Inland basins are land.

    With a sill, a deep bay must also reach the edge through water deeper than
    that. Shallow water belongs to whichever deep part is nearest.
    """
    edge = np.ones_like(z, dtype=bool)
    edge[1:-1, 1:-1] = False
    out = spread_from([edge], z <= -sill) == 1
    if sill > 0:
        out = spread_from([out, (z <= -sill) & ~out], z <= 0) == 1
    return out


def worn_folds(seed, noise, x, y):
    """Relief of folds much older than the run, worn down to parallel ridges.

    Quiet interiors far from today's plate boundaries keep only this grain.
    Returns ridge heights in metres, centred on zero.
    """
    # One direction for the whole map. Turning it with position would squeeze the
    # ridges far from the origin. The warp below bends them instead.
    angle = np.pi * np.random.default_rng([seed, 124]).random()
    along = x * np.cos(angle) + y * np.sin(angle)
    along = along + 42000 * noise(125, 190000) + 9000 * noise(126, 47000)
    out = 0.0
    for wave, height, key in ((27000, 380, 127), (14500, 150, 128)):
        crest = 0.5 + 0.5 * np.cos(2 * np.pi * along / wave)
        # Crests rise and plunge along strike. The gaps let rivers through.
        plunge = np.clip(0.6 + 0.9 * noise(key, 1.4 * wave), 0, 1.3)
        out = out + height * plunge * (crest**1.3 - 0.4)
    # Only some provinces were ever folded.
    return out * 1.2 * ramp(0.4 + 1.5 * noise(129, 210000))


def shoreline(z, d, coast, floor, land, ripple, old):
    """Raise or lower the continent until its land share matches the target."""
    width = 90000
    # A larger continent needs a narrower shelf inside the same square.
    width -= 50000 * np.clip((land - 0.45) / 0.2, 0, 1)
    fade = ramp((d - MARGIN) / (width * (1 + np.clip(coast / 100000, -0.6, 0.8))))

    def shape(lift):
        base = z + lift
        # Compress the inherited heights. Uplift during the run adds to them.
        base = np.where(base > 900, 900 + 0.6 * (base - 900), base)
        # Most land on a planet lies low. High ground is the exception.
        base = base * np.where(base > 0, 0.2 + 0.8 * np.clip(base / 1150, 0, 1), 1)
        # Old folds texture the uplands, not the plains or the young ranges.
        grain = old * ramp((base - 150) / 350) * (1 - ramp((base - 1300) / 500)) * fade
        base = base + grain
        base = base * fade + floor * (1 - fade)
        # Small relief moves the shore only where the coast is gentle.
        base = base + ripple * np.exp(-((base / 350) ** 2)) * fade
        # A closed basin below sea level would become a huge lake, as would a
        # bay behind a strait that uplift and the glacial lowstand can close.
        # Old basins are full of sediment, so start them as low plains.
        sea = ocean(base, STRAIT)
        return np.where(sea, base, np.where(base < 0, -0.25 * base, base)), sea, grain

    low, high = -2000.0, 2000.0
    for _ in range(15):
        lift = (low + high) / 2
        if (~shape(lift)[1][CORE]).mean() < land:
            low = lift
        else:
            high = lift
    # Closing a bay makes the share jump. Keep the nearer side.
    best = min((low, high), key=lambda v: abs((~shape(v)[1][CORE]).mean() - land))
    initial, _, grain = shape(best)
    return initial, fade, grain


def prepare(*, seed=SEED, cells=512, source=None, land=None, size=(SIDE, SIDE)):
    """size is the east and north extent in metres. cells counts 1024 km."""
    wide, high = size
    src = {} if source is None else source
    z, rock, _ = continent(
        src, seed=seed, cells=cells, raw=source is not None, rugged=land is not None,
        size=size,
    )
    x, y, g = src["x"], src["y"], src["guide"]

    def noise(k, w):
        return field(seed, k, x, y, w)

    def outline(power, reach=1.0):
        # Two rounded caps joined by straight sides along the longer axis.
        short = min(wide, high)
        u = np.maximum(0, abs(x - wide / 2) - (wide - short) / 2)
        v = np.maximum(0, abs(y - high / 2) - (high - short) / 2)
        return reach * short / 2 - (u**power + v**power) ** (1 / power)

    edge = np.minimum.reduce([x, y, wide - x, high - y])
    # Round off the corners and vary the continental shelf width along each coast.
    d = np.minimum(edge, outline(3.6))
    coast = (
        58000 * noise(107, 220000)
        + 25000 * noise(108, 73000)
        + 8800 * noise(109, 23500)
    )
    fade = ramp(
        (d - MARGIN) / (140000 + np.clip(coast, -80000, 110000))
    )
    floor = -1250 + 220 * noise(110, 121000)
    initial = z * fade + floor * (1 - fade)
    grain = np.zeros_like(z)
    if land is not None:
        # Capes, bays and islands along the outer coast as well.
        coast = coast + 14000 * noise(117, 11000)
        # The frame only keeps the sea around the map. It cuts plates that reach
        # it along gulfs and headlands, never along a line.
        d = np.minimum(edge, outline(2.7, 1.2))
        d += 60000 * noise(120, 150000) - 12000
        d += 34000 * noise(118, 61000) + 16000 * noise(119, 27000)
        ripple = (
            150 * noise(121, 39000) + 90 * noise(122, 17000) + 45 * noise(123, 8500)
        )
        initial, fade, grain = shoreline(
            z,
            np.minimum(d, edge),
            coast,
            floor,
            land,
            ripple,
            worn_folds(seed, noise, x, y),
        )
    # Each convergent boundary has an independent history of compression.
    lo = np.minimum(g["overriding"], g["descending"])
    hi = np.maximum(g["overriding"], g["descending"])
    pair = lo * PLATES + hi
    c = np.maximum(g["convergence"], 0)
    offset = g["offset"]
    return dict(
        spacing=SIDE // cells,
        initial=initial,
        old_folds=grain,
        rock=rock,
        pair=pair,
        convergence=c,
        offset=offset,
        mask=fade,
        phase=noise(113, 72000) + 0.4 * noise(114, 24000),
        strength=np.clip(
            0.86 + 0.36 * noise(115, 100000) + 0.23 * noise(116, 42000), 0.3, 1.35
        ),
    )


def forcing(a, k, *, mechanical=False):
    # Staggered episodes with overlapping tails; signed migration across each belt.
    p = a["pair"]
    group = (p * 37 + 11) % 5
    start = np.choose(group, [0, 8, 19, 29, 39])
    end = np.choose(group, [14, 25, 36, 47, 51])
    progress = (k - start) / (end - start)
    weight = ramp((k - start) / 3) * ramp((end - k) / 3)
    d = a["offset"] - 16000 * (progress - 0.5)
    # The engine folds rock itself. It needs broad ranges with foothills.
    width, rate = (30000, 72) if mechanical else (18000, 125)
    width = width + 4300 * a["phase"]
    folds = 1.0 if mechanical else 0.82 + 0.18 * np.cos(d / 3800 + 2 * a["phase"])
    load = a["convergence"] * weight * np.exp(-0.5 * (d / width) ** 2) * folds
    h = int(a["spacing"])
    return rate * blur(load, 4200 / h) * a["mask"] * a["strength"]


def validate(z, h=H):
    # All cells outside the inner rectangle connect to open ocean by construction.
    border = np.ones_like(z, dtype=bool)
    margin = 32 + MARGIN // h
    border[margin:-margin, margin:-margin] = False
    assert np.isfinite(z).all() and np.all(z[border] < 0)
    return z[border].max()


def advance(a, active, folder, until=50):
    import sys

    folder.mkdir(parents=True, exist_ok=True)
    name = "active" if active else "quiet"
    z = a["initial"].copy()
    total = np.zeros_like(z)
    last = np.zeros(z.shape, np.uint8)
    validate(z)
    for k in range(1, until + 1):
        path = folder / f"{name}-{k}.npz"
        end = ((k + 4) // 5) * 5
        if k != end and end <= until and (folder / f"{name}-{end}.npz").exists():
            continue
        if k % 5 == 0 and path.exists():
            with np.load(path) as old:
                z, total, last = old["z"], old["total"], old["last"]
            validate(z)
            continue
        if active:
            dz = forcing(a, k)
            total += dz
            last[dz >= 10] = k
            z = z + dz
        z = cycle(z, a["rock"], 0, True, H)
        high = validate(z)
        if k % 5 == 0:
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, z=z, total=total, last=last)
            tmp.replace(path)
            print(name, k, z[CORE].max(), high, file=sys.stderr, flush=True)


def pick_sites(frames):
    z0 = frames[0]
    middle = frames[35]
    end = frames[50]
    # Contrast two neighborhoods, not individual migrating peak cells.
    y, x = np.indices(z0.shape)
    safe = np.minimum.reduce([x, y, 511 - x, 511 - y]) > 12
    early = blur(frames[15], 4)
    late = blur(end, 4)
    gain = late - blur(middle, 4)
    old = np.where(safe & (late < early - 300), early, -np.inf)
    young = np.where(safe & (late > 900), gain, -np.inf)
    assert np.isfinite(old.max()) and young.max() > 0
    return [np.unravel_index(a.argmax(), a.shape) for a in (old, young)]


def evaluate(a, folder):
    z0 = a["initial"][CORE]
    histories = {}
    images = {}
    levels = {}
    for mode in ("quiet", "active"):
        frames = {0: z0}
        for k in range(5, 51, 5):
            with np.load(folder / f"{mode}-{k}.npz") as f:
                validate(f["z"])
                frames[k] = f["z"][CORE]
                if mode == "active" and k == 50:
                    last = f["last"][CORE]
                    total = f["total"][CORE]
        histories[mode] = frames
    sites = pick_sites(histories["active"])
    y, x = np.indices(z0.shape)
    windows = [(y - i) ** 2 + (x - j) ** 2 <= 6**2 for i, j in sites]
    print("mode year peak_m old_local_peak_m young_local_peak_m")
    for mode, frames in histories.items():
        for k, z in frames.items():
            print(
                mode,
                2000 * k,
                "%.1f %.1f %.1f" % (z.max(), *(z[w].max() for w in windows)),
            )
    for site, w in zip(sites, windows):
        print(
            "site east_km north_km",
            int(site[1]) * 2 + 1,
            int(site[0]) * 2 + 1,
            "mean_uplift_m %.1f last_significant_year %d"
            % (total[w].mean(), int(last[w].max()) * 2000),
        )
    print("map ocean_pct minimum_shore_distance_km open_lake_km2")
    for name in ("start", "quiet", "active"):
        z = a["initial"] if name == "start" else np.load(folder / f"{name}-50.npz")["z"]
        m = snapshot(z, True, spacing=H)
        sea = m["sea"]
        buffer = np.minimum.reduce([x, y, 511 - x, 511 - y])
        assert sea[buffer < MARGIN // H].all()
        print(
            name,
            "%.2f %d %.2f"
            % (100 * sea.mean(), 2 * buffer[~sea].min(), m["lake"].sum() * 4),
        )
        images[name] = paint(m, H)
        images[name].save(OUT / f"massifs-{name}.png")
        levels[name] = m
    np.savez_compressed(
        OUT / "massifs.npz",
        initial=z0,
        quiet=histories["quiet"][50],
        active=histories["active"][50],
        uplift_m=total,
        last_pulse_year=last.astype(int) * 2000,
        sea=levels["active"]["sea"],
        lake=levels["active"]["lake"],
        sites=sites,
    )
    chart(images, sites, histories)
    return images


def chart(images, sites, histories):
    im, d, label = sheet(1570, 1040)
    label(
        27,
        18,
        "100 000 ans de modèle    /    Deux histoires tectoniques",
        32,
        bold=True,
    )
    label(
        27,
        73,
        "Région 42    •    1 024 km de côté    •    Maille de 2 km    •    Nord en haut    •    Océan continu sur les quatre bords",
        20,
    )
    colors = ["#ffce80", "#8bf1ec"]
    for k, (key, title) in enumerate(
        zip(
            ("start", "quiet", "active"),
            ("Départ commun", "Érosion seule", "Érosion et soulèvements successifs"),
        )
    ):
        x = 27 + 515 * k
        label(x, 122, title, 22, bold=True)
        im.paste(images[key].resize((485, 485), Image.Resampling.LANCZOS), (x, 169))
        for t, (iy, ix) in enumerate(sites):
            cx = x + (ix + 0.5) * 485 / 512
            cy = 654 - (iy + 0.5) * 485 / 512
            d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), outline="#0d2230", width=5)
            d.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), outline=colors[t], width=3)
            d.ellipse((cx + 8, cy - 31, cx + 34, cy - 5), fill="#0d2230")
            label(cx + 14, cy - 29, "AB"[t], 16, colors[t], True)
    y, x = np.indices((512, 512))
    label(
        27,
        676,
        "Altitude maximale dans un rayon de 12 km    /    Trait plein avec soulèvement, pointillés sans soulèvement",
        19,
    )
    for t, (iy, ix) in enumerate(sites):
        w = (y - iy) ** 2 + (x - ix) ** 2 <= 36
        left = 110 + 770 * t
        label(
            left,
            725,
            ["A    Massif en érosion", "B    Soulèvement récent"][t],
            21,
            colors[t],
            True,
        )
        for h in (0, 1000, 2000, 3000):
            yy = 973 - 0.065 * h
            d.line((left, yy, left + 630, yy), fill="#476070")
            label(left - 78, yy - 9, f"{h} m", 15)
        for mode in ("quiet", "active"):
            pts = [
                (left + k * 12.6, 973 - 0.065 * z[w].max())
                for k, z in histories[mode].items()
            ]
            if mode == "active":
                d.line(pts, fill=colors[t], width=4)
            else:
                for p, q in zip(pts, pts[1:]):
                    for j in range(4):
                        d.line(
                            [
                                tuple((1 - u) * a + u * b for a, b in zip(p, q))
                                for u in (j / 4, j / 4 + 0.14)
                            ],
                            fill="white",
                            width=2,
                        )
        label(left, 990, "Départ", 16)
        label(left + 273, 990, "50 000 ans", 16)
        label(left + 525, 990, "100 000 ans", 16)
    im.save(OUT / "massifs-comparison.png")


def gallery(images):
    import base64
    import io
    import json

    assets = {}
    for key, im in images.items():
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=94, subsampling=0)
        assets[key] = (
            "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        )
    html = """<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Massifs et océan</title><style>body{background:#0d2230;color:#e8f4f3;font:17px/1.5 system-ui;margin:1em auto;max-width:1120px;padding:0 12px}h1{font-size:clamp(22px,3vw,34px);margin:0}select,button{padding:9px 10px;margin:3px;color:#edfaf0;background:#23495e;border:1px solid #6f9faa;border-radius:6px;font:inherit}section{display:flex;flex-wrap:wrap;justify-content:space-between;margin-bottom:12px}article{position:relative;margin:auto;width:min(100%,78vh)}img{display:block;width:100%}#l,#bar,input{position:absolute;inset:0}#bar{border-left:2px solid white;pointer-events:none}input{width:100%;height:100%;margin:0;cursor:ew-resize;opacity:0}article:focus-within{outline:2px solid gold}</style>
<h1>Massifs anciens et soulèvements récents</h1>
<p>1 024 × 1 024 km · 100 000 ans de modèle · Nord en haut. Déplacez la séparation pour comparer les reliefs.</p>
<section><select id="a" aria-label="Gauche"></select><button id="solo">Droite seule</button><button id="both">Comparer</button><select id="b" aria-label="Droite"></select></section>
<article><img id="r" alt="Carte de droite"><img id="l" alt="Carte de gauche"><div id="bar"></div><input id="range" type="range" aria-label="Séparation" min="0" max="100" value="50"></article>
<p>Les deux simulations partent du même continent après le dégel. Les zones de compression se déplacent le long des frontières convergentes selon un calendrier imposé. L’âge décrit le dernier soulèvement, indépendamment de l’âge des roches.</p>
<script>const maps=ASSETS;
const el=id=>document.getElementById(id),a=el('a'),b=el('b'),s=el('range');
function move(){el('bar').style.left=s.value+'%';el('l').style.clipPath='inset(0 '+(100-s.value)+'% 0 0)'}
function update(){el('l').src=maps[a.value];el('r').src=maps[b.value];move()}
for(let t of [a,b]){for(let [k,v] of Object.entries({start:'Départ',quiet:'Érosion seule',active:'Tectonique active'}))t.add(new Option(v,k));t.onchange=update}
a.value='quiet';b.value='active';s.oninput=move;el('solo').onclick=()=>{s.value=0;move()};el('both').onclick=()=>{s.value=50;move()};update()</script></html>"""
    (OUT.parent / "massifs.html").write_text(
        html.replace("ASSETS", json.dumps(assets)), encoding="utf8"
    )


def main():
    import hashlib
    import sys
    from concurrent.futures import ProcessPoolExecutor

    tag = hashlib.sha256((np.__version__ + sys.version).encode())
    for file in sorted(OUT.glob("*.py")):
        tag.update(file.read_bytes())
    folder = OUT / "checkpoints" / tag.hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "ocean.npz"
    if not path.exists():
        tmp = folder / "ocean.tmp.npz"
        np.savez(tmp, **prepare())
        tmp.replace(path)
    with np.load(path) as src:
        a = dict(src)
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(advance, a, mode, folder) for mode in (False, True)]
        for job in jobs:
            job.result()
    gallery(evaluate(a, folder))


if __name__ == "__main__":
    main()
