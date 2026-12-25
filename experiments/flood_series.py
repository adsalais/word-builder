"""Successive regional storms on moving or fixed atlas channels."""

import json
from pathlib import Path
import numpy as np
from migration import FLOODS
from terrain import Terrain, Reaches
from bank_cycle import resistance
from refine import interpolate
from hydro_levels import STORES, prolong, accumulate
from runoff import event

# Metres. The inner windows follow a bend of reach 3248.
CENTER = (640896, 342016)
STEPS = 8
SERIES_STORES = STORES


def axis(c, width, spacing, halo):
    start = (c - width // 2) // spacing - halo
    return (np.arange(width // spacing + 2 * halo) + start) * spacing + spacing / 2


def transfer(parent, x, y, spacing):
    px, py, step, state = parent
    factor = int(step / spacing)

    def indices(t, p):
        idx = np.floor((t - p[0] + step / 2) / spacing).astype(int)
        assert idx.min() >= factor and idx.max() < (len(p) - 1) * factor
        return idx

    return {
        k: prolong(v, indices(x, px), indices(y, py), factor) for k, v in state.items()
    }


def series(
    w,
    width,
    spacing,
    first=0,
    parent=None,
    moving=True,
    center=CENTER,
    stop=8,
    substeps=1,
):
    # PERF (Rust): Measure the halo to core ratio for small windows and long series.
    # A shrinking active window may save work but must preserve the causal radius.
    halo = 2 * STEPS * (stop - first) * substeps
    x, y = [axis(c, width, spacing, halo) for c in center]
    inner = np.s_[halo:-halo, halo:-halo]
    a = w.sample(
        np.rint(x * 1000), np.rint(y * 1000), int(spacing * 1000), channels=False
    )

    def field(name):
        return interpolate(w.data[name], x[None, :] / w.h - 0.5, y[:, None] / w.h - 0.5)

    rain, perm, ice = field("rain"), field("permeability"), field("ice") > 1
    prev = (
        transfer(parent, x, y, spacing)
        if parent
        else {k: np.zeros_like(a["z"]) for k in SERIES_STORES}
    )
    initial, _ = w.reaches.carve(x[None, :], y[:, None], a["z"], epoch=0)
    for epoch in range(first + 1, stop + 1):
        # Between storms, shallow pools continue to infiltrate. Retain the
        # remaining water instead of resetting the surface at every event.
        if epoch > 1:
            sink = np.minimum(prev["ponded"], (0.012 + 0.048 * perm) * (~ice))
            prev["ponded"] = prev["ponded"] - sink
            prev["infiltrated"] = prev["infiltrated"] + sink
        intensity = FLOODS[epoch - 1]
        # PERF (Rust): Only river corridors move. Check how much of the domain needs
        # re-carving, including the previous footprint when channels recede.
        speed = np.zeros_like(initial)
        z, stage = w.reaches.carve(
            x[None, :], y[:, None], a["z"], 3.0, speed, epoch=epoch if moving else 0
        )
        bed = z - prev["incision"]
        fine = np.maximum(0.0, prev["alluvium"] - prev["gravel"])
        # The last event's surviving grains control this event, including
        # across refinement boundaries. Do not mix in the bank strip twice.
        hard = a["resistance"]
        if w.reaches.feedback:
            hard = resistance(hard, fine, prev["gravel"], prev["incision"])
        soil = dict(
            z=bed + prev["alluvium"],
            bedrock=bed,
            fines=fine,
            gravel=prev["gravel"],
        )
        out = event(
            soil,
            rain * intensity,
            perm,
            hard,
            stage,
            speed * intensity,
            ice,
            cell=spacing,
            initial=prev["ponded"],
            pulses=4,
            steps=STEPS,
            regional=True,
            substeps=substeps,
            gravel_fraction=1 - field("mat_fines")
            if "mat_fines" in w.data
            else 0.26 + 0.48 * a["resistance"],
        )
        accumulate(prev, out)
        out["alluvium"] = out["fines"] + out["gravel"]
        prev = {k: out[k] for k in SERIES_STORES}
        water = (
            prev["rain_input"]
            + prev["water_exchange"]
            - prev["ponded"]
            - prev["to_water"]
            - prev["infiltrated"]
        )
        sediment = prev["alluvium"] - prev["incision"] - prev["sediment_exchange"]
        assert np.max(abs(water)) < 1e-9 and np.max(abs(sediment)) < 1e-9
        geom = z - initial
        record = dict(
            epoch=epoch,
            moving=moving,
            feedback=w.reaches.feedback,
            mean_hardness_change=float(
                np.mean(abs(hard[inner] - a["resistance"][inner]))
            ),
            spacing_m=spacing,
            width_m=width,
            max_water_error_m=float(np.max(abs(water[inner]))),
            max_solid_error_m=float(np.max(abs(sediment[inner]))),
            **{k: float(v[inner].sum() * spacing**2) for k, v in prev.items()},
            geometric_cut_m3=float(-np.minimum(0, geom[inner]).sum() * spacing**2),
            geometric_fill_m3=float(np.maximum(0, geom[inner]).sum() * spacing**2),
        )
        yield (
            record,
            (x, y, spacing, prev),
            inner,
            dict(
                z=out["z"][inner],
                initial=initial[inner],
                stage=stage[inner],
                geometry=geom[inner],
            ),
        )


def experiment(path):
    w = Terrain(path)
    controls = {}
    reports = []
    parent = None
    for width in (16000, 8000, 4000):
        for rec, state, sl, view in series(w, width, 32):
            reports.append(rec)
            if width == 16000 and rec["epoch"] == 4:
                # PERF (Rust): A retained parent keeps full halo arrays alive during refinement.
                # Check high-water memory usage versus cropping to child support.
                parent = state
            if rec["epoch"] == 8:
                if width == 16000:
                    np.savez(
                        "crues-16000.npz",
                        **view,
                        x=state[0][sl[1]],
                        y=state[1][sl[0]],
                        **{k: v[sl] for k, v in state[3].items()},
                    )
                controls[width] = (
                    state[0][sl[1]],
                    state[1][sl[0]],
                    {k: v[sl] for k, v in state[3].items()},
                )
                print(width, rec["to_water"], flush=True)
    X, Y, base = controls[16000]
    for width in (8000, 4000):
        x, y, other = controls[width]
        i, j = np.searchsorted(X, x[0]), np.searchsorted(Y, y[0])
        for k in other:
            np.testing.assert_array_equal(
                other[k], base[k][j : j + len(y), i : i + len(x)]
            )
    for width, spacing, first, fork in (
        (4000, 8, 4, 6),
        (1000, 2, 6, 7),
        (250, 0.5, 7, 8),
    ):
        for rec, state, sl, view in series(w, width, spacing, first, parent):
            reports.append(rec)
            if rec["epoch"] == fork:
                parent = state
            if rec["epoch"] == 8:
                print(width, spacing, rec["geometric_cut_m3"], flush=True)
                np.savez(
                    f"crues-{width}.npz",
                    **view,
                    x=state[0][sl[1]],
                    y=state[1][sl[0]],
                    **{k: v[sl] for k, v in state[3].items()},
                )
    for rec, state, sl, view in series(w, 4000, 32, moving=False):
        reports.append(rec)
    w.reaches = Reaches(w, feedback=False)
    for rec, state, sl, view in series(w, 4000, 32):
        reports.append(rec)
    Path("crues.json").write_text(json.dumps(reports, indent=2))


def distance_control(path):
    """Same 4 km boundary and regional state. Change transport substeps alone."""
    w = Terrain(path)
    for rec, state, _, _ in series(w, 16000, 32, stop=4):
        parent = state
    # Match the outer edge of the 125-cell, 32 m control exactly.
    center = tuple(int(axis(c, 4000, 32, 0)[0] - 16 + 2000) for c in CENTER)
    data = []
    for count in (1, 4):
        for rec, state, sl, view in series(
            w, 4000, 8, 4, parent, center=center, substeps=count
        ):
            data.append(dict(**rec, substeps=count))
            print(count, rec["epoch"], rec["to_water"], flush=True)
    Path("crues-distance.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    import sys

    if "--distance" in sys.argv:
        distance_control(sys.argv[1])
    else:
        experiment(sys.argv[1])
