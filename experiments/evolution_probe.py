"""Eight coupled epochs with finite layers, vents, river and slope transport."""

import numpy as np
from marine import deposit
from PIL import Image, ImageDraw, ImageFont
from offline_probe import structure, relief, route, climate, trial, grid, W, OUT, color

N = 128
H = W / N
X, Y = grid(N)
EDGE = np.minimum.reduce([X, Y, W - X, W - Y])
T = np.clip((EDGE - 1000) / 5000, 0, 1)
T = T * T * (3 - 2 * T)
INNER = EDGE >= 6000


def active(layers, continent):
    lava, cap, shale = layers
    ix = np.select([lava > 0, cap > 0, shale > 0, continent], [0, 1, 2, 3], default=4)
    remaining = np.choose(ix, [lava, cap, shale, np.inf, np.inf])
    return ix, remaining


def remove(layers, ix, d):
    for i, a in enumerate(layers):
        a -= np.where(ix == i, d, 0)
        assert a.min() > -1e-10
        a[a < 1e-10] = 0


def slopes(z, sea, lake, runoff, ix):
    slope = np.zeros_like(z)
    dest = np.arange(z.size).reshape(z.shape)
    ids = dest.copy()
    length = np.full_like(z, H)
    coast = np.zeros_like(z)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i == j == 0:
                continue
            step = H * np.hypot(i, j)
            d = (z - np.roll(z, (i, j), (0, 1))) / step
            coast += np.roll(sea, (i, j), (0, 1)) / 8
            better = d > slope
            dest[better] = np.roll(ids, (i, j), (0, 1))[better]
            slope[better] = d[better]
            length[better] = step
    dry = ~(sea | lake)
    angle = np.choose(ix, [40, 36, 26, 42, 40, 30]) - 5 * runoff / (runoff + 0.5)
    excess = np.maximum(0, slope - np.tan(np.radians(angle))) * length * dry
    return excess, dest, coast * dry


def transport(stock, requested, dest, sea, limit, landing=None):
    amount = np.minimum(np.minimum(stock, requested), limit)
    inflow = np.bincount(dest.ravel(), amount.ravel(), minlength=stock.size).reshape(
        stock.shape
    )
    ratio = np.where(sea, 1, np.minimum(1, limit / np.maximum(inflow, 1e-30)))
    accepted = amount * ratio.ravel()[dest]
    stock -= accepted
    stock += np.where(sea, 0, inflow * ratio)
    if landing is not None:
        landing[:] = np.where(sea, inflow, 0)
    return inflow[sea].sum()


def stats(z, inner=INNER):
    sea, lake, *_ = route(z)
    dry = ~(sea | lake)
    near = np.zeros_like(sea)
    for axis in (0, 1):
        for d in (-1, 1):
            near |= np.roll(sea, d, axis)
    # Only above-water relief between two dry centers counts.
    rise = np.zeros_like(z)
    for axis in (0, 1):
        for d in (-1, 1):
            rise = np.maximum(
                rise,
                np.where(
                    np.roll(dry & inner, d, axis), abs(z - np.roll(z, d, axis)), 0
                ),
            )
    angle = np.degrees(np.arctan(rise / H))
    use = dry & inner
    return (
        100 * dry.mean(),
        100 * lake.mean(),
        np.percentile(z[dry], 99),
        angle[use].max(),
        angle[use & near].max(initial=0),
        int((use & (angle >= 60)).sum()),
    )


def fetch(sea, weights=(0.5, 0.2, 0.15, 0.15)):
    """Upwind uninterrupted water in four directions, clipped at domain edges."""
    exposure = np.zeros_like(sea, float)
    for weight, axis, sign in zip(weights, (1, 1, 0, 0), (1, -1, 1, -1)):
        wet = np.moveaxis(sea, axis, -1)[:, ::sign]
        position = np.arange(wet.shape[1])
        lengths = position - np.maximum.accumulate(np.where(wet, -1, position), axis=1)
        reach = np.zeros_like(exposure)
        reach[:, 1:] = lengths[:, :-1] * H
        exposure += weight * np.moveaxis(
            (1 - np.exp(-reach / 8000))[:, ::sign], -1, axis
        )
    return exposure


def evolve(
    seed,
    dt=25,
    use_fetch=False,
    atlas_data=None,
    *,
    retain_marine=True,
    ice_model=None,
    volcanism=None,
    observe_epoch=None,
    scenario=None,
    domain=None,
):
    """Run coupled evolution. Set retain_marine=False for the export-only control."""
    if domain is None:
        x, y, taper, edge, inner = X, Y, T, EDGE, INNER
        climate_at = climate
        history = []
        guide = {} if volcanism is not None else None
        fields = structure(seed, history=history, tectonics=guide)
        initial, *_ = relief(seed, N, fields, blend=5000, contrast=0.45)
        continent = fields[1]
        if scenario is not None:
            initial, history = scenario(initial, history, guide)
    else:
        x, y, taper, edge, inner = domain.grid
        climate_at = domain.climate
        initial, continent, history, guide = domain.fields
    marine_ledger = np.zeros(6)
    gross_deposit = np.zeros_like(x)
    gross_scour = np.zeros_like(x)
    emerged_ever = np.zeros_like(inner)
    marine_history = []
    river_input = np.zeros_like(x)
    slide_input = np.zeros_like(x)
    marine = np.zeros_like(x)
    vents = []
    loose = 0.1 * (initial > 0)
    rock = initial - loose
    layers = np.stack([np.zeros_like(rock), 25.0 * continent, 20.0 * continent])
    cumulative = np.zeros_like(rock)
    previous = np.zeros_like(rock)
    totals = np.zeros(6)
    snapshots = [initial.copy()]
    print(
        "seed",
        seed,
        "dt",
        dt,
        "epoch dry_pct lake_pct p99_m max_inland_or_coast_deg near_sea_deg count60 exposed_subcap_cells",
    )
    for epoch, (up, f) in enumerate(history, 1):
        rock += (up - previous) * taper
        previous = up
        if volcanism is not None:
            if hasattr(volcanism, "displacement"):
                shift = volcanism.displacement(epoch)
                rock += shift
                cumulative += shift
            for a, b, lava in volcanism.events(epoch, guide[epoch], rock + loose):
                vents.append((int(a), int(b)))
                cumulative += lava
                layers[0] += lava
                rock += lava
        elif epoch in (2, 5):
            # Two distinct vents on elevated, active interior land.
            candidates = inner & (rock > 0) & (layers[0] == 0) & (cumulative == 0)
            a, b = np.unravel_index(
                np.argmax(np.where(candidates, up + 200 * f, -np.inf)), up.shape
            )
            vents.append((int(a), int(b)))
            r = np.hypot(x - x[a, b], y - y[a, b]) / 2000
            lava = (
                np.maximum(0, 180 * (1 - r) - 55 * np.maximum(0, 1 - r / 0.18)) * taper
            )
            cumulative += lava
            layers[0] += lava
            rock += lava
        for _ in range(int(200 / dt)):
            z = rock + loose
            sea, lake, idx, rec, depth = route(z)
            rain, runoff = climate_at(z, sea, lake)
            limit = 0.02 * H * dt / 25
            ix, left = active(layers, continent)
            glacial_sea = np.zeros_like(z)
            held = 0.0
            if ice_model is not None:
                old = ice_model.debris.sum()
                runoff, lift, ice_cut, delivery = ice_model.step(
                    epoch, dt, z, ~(sea | lake), runoff, loose, left
                )
                held = ice_model.debris.sum() - old
                glacial_sea = delivery * sea
                loose += delivery * (~sea) - lift
                remove(layers, ix, ice_cut)
                rock -= ice_cut
                ix, left = active(layers, continent)
            k = np.choose(ix, [0.06, 0.09, 0.20, 0.05, 0.06]) * (1 + f)
            channels, discharge, _, _, er, dep, out = trial(
                z,
                k,
                sea,
                lake,
                idx,
                rec,
                runoff,
                limit,
                dt,
                loose,
                left,
                depth,
                river_input,
                spacing=H,
            )
            take = np.minimum(loose, er)
            cut = np.minimum(left, er - take)
            loose += dep - take
            rock -= cut
            remove(layers, ix, cut)
            ix, left = active(layers, continent)
            excess, dest, coast = slopes(
                rock + loose, sea, lake, runoff, np.where(loose > 0, 5, ix)
            )
            wear = np.minimum.reduce([0.005 * dt * (1 + f), excess / 4, left]) * (
                loose <= 0
            )
            remove(layers, ix, wear)
            rock -= wear
            loose += wear
            slide = transport(
                loose,
                np.minimum(loose, excess / 2) * (1 - np.exp(-dt / 20)),
                dest,
                sea,
                limit,
                slide_input,
            )
            ix, left = active(layers, continent)
            if use_fetch:
                coast *= fetch(sea)
            wave = np.minimum.reduce([coast * 0.01 * dt, np.maximum(0, rock), left]) * (
                loose <= 0
            )
            remove(layers, ix, wave)
            rock -= wave
            marine += wave
            slide_input += glacial_sea
            slide += glacial_sea.sum()
            export = out / H**2 + slide + wave.sum()
            if retain_marine:
                protected = np.zeros_like(sea)
                mouths = rec[(channels & (discharge > 0)).ravel()]
                protected.flat[mouths] = True
                protected &= sea
                placed, scour, residual = deposit(
                    rock,
                    loose,
                    sea,
                    protected,
                    river_input / H**2,
                    slide_input,
                    wave,
                    fetch(sea),
                    limit,
                    dt,
                )
                assert abs(export + scour.sum() - placed.sum() - residual) < 1e-7
                export = residual
                marine_ledger += [
                    out / H**2,
                    slide,
                    wave.sum(),
                    placed.sum(),
                    scour.sum(),
                    export,
                ]
                gross_deposit += placed
                gross_scour += scour
                emerged_ever |= sea & (rock + loose > 0)
            dz = rock + loose - z
            assert np.isfinite(dz).all() and loose.min() >= -1e-10
            assert abs(dz).max() <= 0.04 * H + 1e-8
            assert abs(dz.sum() + export + held) < 1e-7
            totals += [cut.sum(), dep.sum(), wear.sum(), wave.sum(), export, er.sum()]
        final = rock + loose
        marine_history.append(marine_ledger.copy() * H**2)
        assert (
            abs(
                (initial + up * taper + cumulative - final).sum()
                - totals[4]
                - (ice_model.debris.sum() if ice_model is not None else 0)
            )
            < 1e-6
        )
        if epoch in (1, 4, 8):
            print(
                epoch,
                " ".join("%.2f" % v for v in stats(final, inner)),
                int(
                    (
                        continent
                        & (layers[1] == 0)
                        & (layers[0] == 0)
                        & (loose <= 1e-9)
                    ).sum()
                ),
            )
        if observe_epoch is not None:
            observe_epoch(epoch, final, layers[0])
        if epoch in (4, 8):
            snapshots.append(final)
    # Check ocean connectivity independently, disallowing corner-only paths.
    sea, lake, *_ = route(final)
    four = np.zeros_like(sea)
    four[0, 0] = True
    for _ in range(final.size):
        grown = (final <= 0) & (
            four
            | np.roll(four, 1, 0)
            | np.roll(four, -1, 0)
            | np.roll(four, 1, 1)
            | np.roll(four, -1, 1)
        )
        if np.array_equal(four, grown):
            break
        four = grown
    assert np.all(four <= sea) and not (four & lake).any()
    print(
        "sea max edge distance km D8 %.2f D4 %.2f corner_only_km2 %.2f central32_sea_pct %.2f"
        % (
            edge[sea].max() / 1000,
            edge[four].max() / 1000,
            (sea & ~four).sum() * H**2 / 1e6,
            100 * sea[edge >= 16000].mean(),
        )
    )
    static = initial + up * taper + cumulative
    print("no surface processes", " ".join("%.2f" % v for v in stats(static, inner)))
    print(
        "Mm3 bed_cut deposition breakdown wave_transfer total_export gross_fluvial"
        if retain_marine
        else "Mm3 bed_cut deposition breakdown wave_export total_export gross_fluvial",
        " ".join("%.3f" % v for v in totals * H**2 / 1e6),
    )
    print(
        "absolute surface change vs static median/p95/peak m",
        " ".join(
            "%.3f" % v for v in np.percentile(abs(final - static)[inner], [50, 95, 100])
        ),
    )
    print(
        "vent sites",
        vents,
        "wave removal max m %.3f deep interior Mm3 %.3f affected interior cells %d"
        % (
            marine.max(),
            marine[edge >= 16000].sum() * H**2 / 1e6,
            (marine[edge >= 16000] > 0).sum(),
        ),
    )
    if atlas_data is not None:
        # Diagnostic only. Do not apply a further step to the final terrain.
        sea, lake, idx, rec, depth = route(final)
        _, runoff = climate_at(final, sea, lake)
        ix, left = active(layers, continent)
        k = np.choose(ix, [0.06, 0.09, 0.20, 0.05, 0.06]) * (1 + f)
        outlet = np.zeros_like(final)
        mask, q, *_ = trial(
            final,
            k,
            sea,
            lake,
            idx,
            rec,
            runoff,
            0.02 * H * dt / 25,
            dt,
            loose,
            left,
            depth,
            outlet,
            spacing=H,
        )
        atlas_data.update(
            initial=initial,
            marine_ledger=marine_ledger * H**2,
            marine_history=np.array(marine_history),
            gross_deposit=gross_deposit,
            gross_scour=gross_scour,
            emerged_ever=emerged_ever,
            z=final,
            sea=sea,
            lake=lake,
            material=ix,
            stock=loose,
            exposure=fetch(sea),
            river=mask,
            q=q,
            load=outlet / dt,
            layers=layers,
        )
    return snapshots + [final - static], totals, vents


def atlas(rows, filename="evolution.png"):
    im = Image.new("RGB", (1400, 1150), "#112333")
    pen = ImageDraw.Draw(im)

    def label(x, y, s, size=19):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default()
        pen.text((x, y), s, font=font, fill="#edf5ee")

    label(25, 14, "Regional evolution   /   64 km square, 500 m cells", 28)
    for j, title in enumerate(
        [
            "Initial surface",
            "800 model years",
            "1,600 model years",
            "Surface processes alone",
        ]
    ):
        label(25 + j * 345, 61, title)
    for i, (seed, panels) in enumerate(rows):
        for j, z in enumerate(panels):
            if j < 3:
                sea, lake, *_ = route(z)
                a = color(
                    z,
                    [0, 200, 600, 1000],
                    [(86, 148, 101), (173, 184, 114), (174, 123, 83), (244, 241, 233)],
                )
                dy, dx = np.gradient(z, H)
                a *= np.clip(0.95 + dy - dx, 0.5, 1.3)[:, :, None]
                a[sea] = [24, 65, 101]
                a[lake] = [78, 180, 210]
            else:
                a = color(
                    z, [-60, 0, 60], [(181, 52, 30), (233, 232, 218), (15, 131, 157)]
                )
            x, y = 25 + j * 345, 96 + i * 337
            im.paste(
                Image.fromarray(a[::-1].clip(0, 255).astype("uint8")).resize(
                    (320, 320)
                ),
                (x, y),
            )
            if j == 0:
                pen.rectangle((x, y, x + 106, y + 30), fill="#112333")
                label(x + 6, y + 2, f"Seed {seed}")
    label(
        25,
        1110,
        "North up   /   Cyan lakes   /   Last column compares final terrain to the same uplift and lava alone. Red −60 m, teal +60 m.",
        18,
    )
    im.save(OUT / filename)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--export-only", action="store_true", help="Reproduce the export-only controls"
    )
    args = parser.parse_args()
    if not args.export_only:
        rows = [(s, evolve(s, use_fetch=True)[0]) for s in (7, 42, 137)]
        atlas(rows, "evolution-marine.png")
        raise SystemExit
    channel = np.zeros((N, N), bool)
    channel[12, 10:50] = True
    channel[13, 10:12] = True
    west = fetch(channel, (1, 0, 0, 0))
    assert west[12, 50] > west[13, 12] > 0 and west[12, 51] == 0
    assert np.allclose(west, fetch(channel[:, ::-1], (0, 1, 0, 0))[:, ::-1])
    rows = []
    for seed in (7, 42, 137):
        panels, base, vents = evolve(seed, retain_marine=False)
        print("fetch variant")
        alt, flux, other_vents = evolve(seed, use_fetch=True, retain_marine=False)
        assert other_vents == vents and len(vents) == 2
        print(
            "fetch change wave pct %.2f elevation MAE m %.4f"
            % (100 * (flux[3] / base[3] - 1), abs(alt[2] - panels[2]).mean())
        )
        rows.append((seed, panels))
        if seed == 7:
            other, half, _ = evolve(seed, 12.5, retain_marine=False)
            print(
                "half step % change",
                " ".join("%+.2f" % v for v in (half / base - 1) * 100),
            )
            print("half step final MAE m %.3f" % abs(other[2] - panels[2]).mean())
    atlas(rows)
