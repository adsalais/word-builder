"""Seasonal moisture transport. Depths are annual water equivalents in m."""

import numpy as np
import climate_zones as zones


MIXING = 30000.0  # Sideways spread, variance per metre travelled over 2 h.
LIFT = 2300.0  # Climb in metres that wrings out most of the vapour.


def sweep(z, sea, source, h, direction, rise=None, room=None, mix=0, slant=0, lift=1750.0):
    """slant drifts the air one row aside every second column, to the left or
    right of its path. Winds along the grid axes alone would rule straight
    edges into the rain."""
    # Rotate to sweep upwind to downwind. Each marine cell replenishes vapor.
    terrain, ocean, recycling = [np.rot90(a, direction) for a in (z, sea, source)]
    # Rain readiness and vapour capacity of the air, by latitude when given.
    one = np.ones_like(terrain)
    rise = one if rise is None else np.rot90(rise, direction)
    room = one if room is None else np.rot90(room, direction)
    rain = np.zeros_like(terrain, dtype=float)
    vapor = np.zeros(len(terrain))
    cloud = vapor.copy()
    last = vapor.copy()
    ocean_input = 0.0
    lost = 0.0
    stretch = np.hypot(1, 0.5) if slant else 1.0
    for j in range(terrain.shape[1]):
        if slant and j % 2:
            # The air that leaves the side of the map is gone.
            gone = -1 if slant > 0 else 0
            lost += vapor[gone] + cloud[gone]
            for air in (vapor, cloud, last):
                air[:] = np.roll(air, slant)
                air[0 if slant > 0 else -1] = 0
        # Eddies spread moisture sideways, or each row would rain on its own.
        for _ in range(mix):
            for air in (vapor, cloud):
                step = 0.25 * np.diff(air)
                air[:-1] += step
                air[1:] -= step
        wet = ocean[:, j]
        recharge = np.maximum(0, 195000 * room[:, j] - vapor) * wet
        ocean_input += recharge.sum()
        vapor += recharge + recycling[:, j] * h
        height = np.maximum(0, terrain[:, j])
        fraction = 1 - np.exp(
            -h * stretch / 260000 * rise[:, j]
            - np.maximum(0, height - last) / lift * np.minimum(1, 0.25 + rise[:, j])
        )
        condensed = fraction * vapor
        vapor -= condensed
        cloud += condensed
        release = cloud * (1 - np.exp(-h * stretch / 16000))
        cloud -= release
        rain[:, j] = release / h
        last = height.copy()
    assert np.isclose(
        ocean_input + source.sum() * h, rain.sum() * h + cloud.sum() + vapor.sum() + lost
    )
    return np.rot90(rain, -direction)


def zonal(z, sea, stored, h, temp, lat, seasonal, recycle, dryness=0.0):
    """Rain belts, winds and temperature by latitude. Same outputs as climate."""
    temp = np.broadcast_to(np.asarray(temp, dtype=float), z.shape)
    # Warm air holds more vapour.
    room = np.clip(np.exp(0.045 * (temp - 15)), 0.4, 1.7)
    # Sinking air is dry. dryness from 0 to 1 sets how dry, world by world.
    room = room * (1 - 0.93 * dryness * zones.bump(lat, 25, 11))
    mix = max(1, round(MIXING / h))
    shifts = (zones.SHIFT, -zones.SHIFT) if seasonal else (0.0,)

    def seasons(source):
        out = []
        for shift in shifts:
            # In northern summer the belts move north. The thermal equator
            # stays on the map, so both seasons rain at its southern edge.
            blend = np.clip((lat - 12) / 12, 0, 1)
            local = (1 - blend) * abs(lat - 0.5 * (shift + zones.SHIFT)) + blend * (
                lat - shift
            )
            rise = zones.belts(local)
            share = zones.winds(local)
            out.append(
                sum(
                    0.5 * w * sweep(z, sea, source, h, k, rise, room, mix, side, LIFT)
                    for k, w in enumerate(share)
                    for side in (-1, 1)
                )
            )
        return np.stack(out)

    initial = seasons(np.zeros_like(z))
    ground = zones.at_ground(temp, z, lat)
    potential, evap = zones.evaporation(initial.mean(0), ground)
    evap = evap * (~sea)
    lake_evap = np.minimum(stored / 2000, np.maximum(0, potential - evap)) * (~sea)
    seasonal_rain = seasons(0.62 * evap + lake_evap) if recycle else initial
    rain = seasonal_rain.mean(0) * (~sea)
    _, evap = zones.evaporation(rain, ground)
    return seasonal_rain * (~sea), np.maximum(0, rain - evap), lake_evap


def climate(z, sea, stored, h, temp, seasonal=True, recycle=True, lat=None, dryness=0.0):
    if lat is not None:
        return zonal(z, sea, stored, h, temp, lat, seasonal, recycle, dryness)
    # Two equal seasons with different prevailing winds. Linear mixing allows
    # sharing four directional solutions between the two seasons.
    winds = (
        ((0.62, 0.23, 0.10, 0.05), (0.14, 0.08, 0.42, 0.36)) if seasonal else ((1.0,),)
    )

    def seasons(source):
        directions = [sweep(z, sea, source, h, k) for k in range(len(winds[0]))]
        return np.stack(
            [sum(w * r for w, r in zip(weights, directions)) for weights in winds]
        )

    initial = seasons(np.zeros_like(z))
    potential = np.maximum(0, 0.022 * (temp + 6 - 0.0065 * np.maximum(0, z)))
    evap = np.minimum(initial.mean(0) * 0.51, potential) * (~sea)
    lake_evap = np.minimum(stored / 2000, np.maximum(0, potential - evap)) * (~sea)
    seasonal_rain = seasons(evap + lake_evap) if recycle else initial
    rain = seasonal_rain.mean(0) * (~sea)
    liquid = np.maximum(0, rain - evap)
    return seasonal_rain * (~sea), liquid, lake_evap
