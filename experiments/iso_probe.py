"""Compare identical rock and tectonic forcing with and without regional isostasy.

The motion comes from the atlas, so overlapping sites always agree on it.
"""

import argparse
import numpy as np
from active_erosion import displacement
from long_erosion import inputs, Column, evolve, SITES
from isostasy import LENGTH, DELAY
from terrain import Terrain


def run(atlas, site, gain=0.25, cycles=240):
    if cycles < 4:
        raise ValueError("need four cycles")
    w = Terrain(atlas)
    a = inputs(w, *SITES[site], 160, 80)
    dz = displacement(w, a, gain, atlas)
    rebound = displacement(w, a, gain, atlas, "isostasy")
    steps = [1, cycles // 4, cycles // 2, cycles]
    result = dict(
        **a,
        seed=w.seed,
        steps=steps,
        gain=gain,
        dz=dz,
        isostasy=rebound,
        length=LENGTH,
        delay=DELAY,
    )
    col = Column(w, a, cycles, "deformed")
    for mode, move in (("coupled", dz), ("control", dz - rebound)):
        d = evolve(a, col, cycles, steps, uplift=move)
        result[mode + "_frames"] = np.stack(list(d["snapshots"].values()))
        for k in ("removed", "export", "fine", "gravel"):
            result[mode + "_" + k] = d[k]
        print(site, mode, d["removed"].mean(), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("atlas")
    p.add_argument("--site", choices=SITES, required=True)
    p.add_argument("--gain", type=float, default=0.25)
    p.add_argument("--cycles", type=int, default=240)
    args = p.parse_args()
    np.savez_compressed(args.site + ".npz", **run(**vars(args)))
