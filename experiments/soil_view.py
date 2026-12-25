"""Generate a standalone interactive cross-check of the simulated soil grids."""

import argparse
import base64
import io
from pathlib import Path
import numpy as np
from PIL import Image


def maps(path):
    with np.load(path) as a:
        z = a["z"]
        delta = z - a["pre_rain"]
        wet = a["water"] > z
        layers = [
            a["fines"],
            a["gravel"],
            a["weathered"],
            z - a["pre_soil"],
            delta,
            a["runoff"],
            a["infiltrated"],
            a["ponded"],
            a["regional_water"],
            a["regional_change"],
            delta - a["regional_change"],
            a["water_exchange"],
        ]
    sy, sx = np.gradient(z, 0.1)
    light = np.clip(
        0.76 + 0.3 * (-sx + sy + 0.5) / np.sqrt(1 + sy**2 + sx**2), 0.48, 1.12
    )
    alpha = np.clip((layers[0] + layers[1]) / 0.14, 0, 1)
    fraction = layers[0] / np.maximum(layers[0] + layers[1], 1e-8)
    rock = np.array([50, 67, 86])
    for_plot = rock + alpha[..., None] * (
        np.array([192, 132, 72]) - rock + fraction[..., None] * np.array([40, 85, 80])
    )
    image = Image.fromarray(
        np.uint8(np.clip(for_plot * light[..., None], 0, 255))[::-1]
    )

    def encode(img):
        data = io.BytesIO()
        img.save(data, format="PNG")
        return base64.b64encode(data.getvalue()).decode()

    def overlay(color, strength):
        base = (
            np.where(wet[..., None], np.array([21, 59, 80]), np.array([54, 61, 65]))
            * light[..., None]
        )
        mix = strength[..., None]
        return Image.fromarray(
            np.uint8(np.clip(base * (1 - mix) + color * mix, 0, 255))[::-1]
        )

    change = overlay(
        np.where((delta < 0)[..., None], [255, 125, 57], [68, 227, 202]),
        np.sqrt(np.clip(abs(delta) / 0.04, 0, 1)),
    )
    flow = overlay(
        np.array([97, 196, 255]), np.clip(np.log1p(layers[5] * 80) / np.log(17), 0, 1)
    )
    regional = overlay(
        np.array([140, 236, 255]), np.clip(np.log1p(150 * layers[8]) / np.log(16), 0, 1)
    )
    values = np.stack(layers, axis=-1)[::-1]
    mm = np.rint(values * 1000).clip(-32768, 32767).astype("<i2")
    raw = base64.b64encode(mm.tobytes()).decode()
    template = Path(__file__).with_name("soil.html").read_text()
    path = Path(path)
    image.save(path.with_suffix(".png"))
    change.save(path.with_name(path.stem + "-bilan.png"))
    flow.save(path.with_name(path.stem + "-flux.png"))
    path.with_suffix(".html").write_text(
        template.replace("MAPDATA", encode(image))
        .replace("CHANGEDATA", encode(change))
        .replace("FLOWDATA", encode(flow))
        .replace("REGIONALDATA", encode(regional))
        .replace("GRIDDATA", raw)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("npz")
    maps(p.parse_args().npz)
