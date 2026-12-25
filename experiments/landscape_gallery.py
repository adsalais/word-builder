"""Portable comparison for the 256 km experiment. No network access required."""

from pathlib import Path
import base64
import io
import json
from PIL import Image

ROOT = Path(__file__).parent


def make():
    labels = [
        "Relief initial",
        "1 · Soulèvement et plis",
        "2 · Incision des vallées",
        "3 · Transport des sédiments",
        "4 · Niveau marin variable",
        "5 · Massifs anciens et récents",
        "6 · Glaciers, volcans et lacs",
        "Référence 256 km",
        "Relief local et résistance variable",
        "Bassins jeunes",
    ]
    images = []
    for i in range(len(labels)):
        buf = io.BytesIO()
        with Image.open(ROOT / f"landscape-{i}.png") as im:
            im.save(buf, "JPEG", quality=94, subsampling=0)
        images.append(
            "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        )
    html = """<!DOCTYPE html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Comparaison des paysages</title>
<style>body{background:#0d2230;color:#e8f4f3;font:17px/1.5 system-ui;margin:1em auto;max-width:1160px;padding:0 12px}h1{font-size:clamp(22px,3vw,34px);margin:0}select,button{padding:9px 10px;margin:3px;color:#edfaf0;background:#23495e;border:1px solid #6f9faa;border-radius:6px;font:inherit;max-width:96%}section{display:flex;flex-wrap:wrap;justify-content:space-between;margin-bottom:12px}article{position:relative;margin:auto;width:min(100%,78vh)}img{display:block;width:100%}#l,#bar,input{position:absolute;inset:0}#bar{border-left:2px solid white;pointer-events:none}input{width:100%;height:100%;margin:0;cursor:ew-resize;opacity:0}article:focus-within{outline:2px solid gold}strong{color:#ffce80}</style>
<h1>Région 42 · Du relief tectonique au paysage</h1>
<p>256 km de côté · Maille de 500 m · Nord en haut · Déplacez le curseur sur la carte pour comparer les versions.</p>
<section><select id="left" aria-label="Carte de gauche"></select><button id="solo">Voir la droite seule</button><button id="both">Comparer</button><select id="right" aria-label="Carte de droite"></select></section>
<article><img id="r" alt="Carte de droite"><img id="l" alt="Carte de gauche"><div id="bar"></div><input id="range" type="range" aria-label="Séparation" min="0" max="100" value="50"></article>
<p id="info"></p>
<p>Le vert indique les basses terres, l’ocre les hauteurs et le blanc les sommets. Le bleu clair signale les lacs. Les vues antérieures à l’étape 6 affichent les dépressions remplies jusqu’au seuil de débordement. Ensuite, le bilan des lacs détermine les eaux de plus de 1,5 m de profondeur.</p>
<script>const labels=LABELS,imgs=IMAGES,stats=STATS;
const el=id=>document.getElementById(id),a=el('left'),b=el('right'),s=el('range');
function move(){el('bar').style.left=s.value+'%';el('l').style.clipPath='inset(0 '+(100-s.value)+'% 0 0)'}
function update(){el('l').src=imgs[a.value];el('r').src=imgs[b.value];el('info').textContent=[a,b].map(t=>labels[t.value]+' · '+stats[t.value]).join('   /   ');move()}
for(let t of [a,b]){labels.forEach((v,i)=>t.add(new Option(v,i)));t.onchange=update}
a.value=7;b.value=8;s.oninput=move;el('solo').onclick=()=>{s.value=0;move()};el('both').onclick=()=>{s.value=50;move()};update()</script></html>"""
    stats = json.loads((ROOT / "landscape-stats.json").read_text())
    html = (
        html.replace("LABELS", json.dumps(labels))
        .replace("STATS", json.dumps(stats))
        .replace("IMAGES", json.dumps(images))
    )
    (ROOT.parent / "paysages.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    make()
