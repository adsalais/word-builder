"""Factorial experiment with continued vertical motion and variable rock strength."""

import argparse
import numpy as np
from glacial_relief import surface
from long_erosion import inputs, Column, evolve, SITES
from terrain import Terrain


def displacement(w, a, gain, path, layer="uplift"):
    """Continue an atlas motion locally. Uplift already includes isostasy."""
    if not np.isfinite(gain):
        raise ValueError("invalid gain")
    with np.load(path) as atlas:
        if layer not in atlas:
            raise ValueError(f"atlas has no {layer} layer, rebuild it with engine.py")
        history = atlas[layer]
    dz = gain * surface(history, a["x"] / w.h - 0.5, a["y"] / w.h - 0.5)
    return np.where(a["outlet"], 0.0, dz)


def run(atlas, site, gain=0.25, cycles=240):
    if cycles < 4:
        raise ValueError("need four cycles")
    w = Terrain(atlas)

    a = inputs(w, *SITES[site], 160, 80)
    dz = displacement(w, a, gain, atlas)
    steps = [1, cycles // 4, cycles // 2, cycles]
    result = dict(z=a["z"], r=a["r"], seed=w.seed, steps=steps, gain=gain, dz=dz)
    for mode in ("deformed", "uniform"):
        col = Column(w, a, cycles, mode)
        for label, move in (("passive", None), ("active", dz)):
            d = evolve(a, col, cycles, steps, uplift=move)
            prefix = mode + "_" + label + "_"
            result[prefix + "frames"] = np.stack(list(d["snapshots"].values()))
            for k in ("removed", "export", "fine", "gravel"):
                result[prefix + k] = d[k]
            print(site, prefix, d["removed"].mean(), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas")
    p.add_argument("--site", choices=SITES, required=True)
    p.add_argument("--gain", type=float, default=0.25)
    p.add_argument("--cycles", type=int, default=240)
    args = p.parse_args()
    np.savez_compressed(args.site + ".npz", **run(**vars(args)))
