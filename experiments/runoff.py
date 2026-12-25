"""One bounded rainfall event on the 10 cm surface. All stores are metres."""

import numpy as np

STEPS = 16
HALO = 2 * STEPS


def route(head, frozen, cell=0.1, split=False):
    """Closed edges. Use squared downhill grades regionally and steepest locally."""
    # PERF (Rust): Regional routing stores eight directional weights per cell.
    # Test recomputing weights versus retaining them across water and sediment passes.
    parts = []
    weights = np.zeros_like(head) if split else None
    slope = np.zeros_like(head)
    target = np.arange(head.size).reshape(head.shape)
    offsets = np.zeros_like(target)
    for dy, dx in (
        (1, 0),
        (-1, 0),
        (0, 1),
        (0, -1),
        (1, 1),
        (-1, 1),
        (1, -1),
        (-1, -1),
    ):
        donor = tuple(
            slice(max(0, -d), n - max(0, d)) for n, d in zip(head.shape, (dy, dx))
        )
        receiver = tuple(
            slice(max(0, d), n - max(0, -d)) for n, d in zip(head.shape, (dy, dx))
        )
        s = (head[donor] - head[receiver]) * (1 / (cell * np.hypot(dy, dx)))
        s[frozen[receiver]] = 0
        if split:
            weight = np.maximum(0, s) ** 2
            weights[donor] += weight
            parts.append((donor, receiver, weight))
        else:
            take = s > slope[donor]
            offsets[donor][take] = dy * head.shape[1] + dx
        np.maximum(slope[donor], s, out=slope[donor])
    slope[frozen] = 0
    if split:
        weights[weights == 0] = 1.0
        for donor, _, weight in parts:
            weight /= weights[donor]

        def scatter(flux):
            # PERF (Rust): Parallel scatter risks contention and nondeterministic sums.
            # Compare fixed-order receiver gathers and tile-local exchange buffers.
            result = np.zeros_like(head)
            for donor, receiver, weight in parts:
                result[receiver] += flux[donor] * weight
            return result
    else:
        dest = (target + offsets).ravel()

        def scatter(flux):
            return np.bincount(dest, weights=flux.ravel(), minlength=head.size).reshape(
                head.shape
            )

    return scatter, slope


def event(
    soil,
    rain,
    permeability,
    hard,
    stage,
    velocity,
    frozen,
    steps=STEPS,
    cell=0.1,
    pulses=8,
    initial=None,
    regional=False,
    substeps=1,
    gravel_fraction=0.0,
):
    """Route rain and bed load synchronously. A prescribed reach absorbs runoff.

    River velocity drives cross-bank material exchange only. The reach's
    discharge and water level are boundary conditions, outside the rain budget.
    """
    z0 = soil["z"]
    bed = soil["bedrock"].copy()
    fine = soil["fines"].copy()
    gravel = soil["gravel"].copy()
    depth, received, soaked, drained, through, load, scour = [
        np.zeros_like(z0) for _ in range(7)
    ]
    water_exchange = np.zeros_like(z0)
    sediment_exchange = np.zeros_like(z0)
    if initial is not None:
        depth += initial
    pulse = 0.009 * rain / (1 + rain) * (~frozen)
    infiltration = 0.00045 + 0.0035 * np.clip(permeability, 0, 1)
    if regional:
        infiltration *= 0.2
    if substeps < 1:
        raise ValueError("positive substeps required")
    infiltration /= substeps
    for tick in range(steps * substeps):
        z = bed + fine + gravel
        wet = z <= stage
        falling = (
            pulse * (~wet)
            if tick % substeps == 0 and tick // substeps < pulses
            else 0.0
        )
        received += falling
        depth += falling
        drained += np.where(wet, depth, 0.0)
        depth[wet] = 0.0
        sink = np.minimum(infiltration, depth)
        soaked += sink
        depth -= sink
        # The small submerged gradient directs bed load off the bank toe.
        head = np.maximum(z, stage) + depth - 0.1 * np.maximum(stage - z, 0.0)
        incoming, slope = route(head, frozen, cell, split=regional)

        flow = np.minimum(0.78 * depth, 0.44 * cell * slope)
        depth -= flow
        inflow = incoming(flow)
        depth += inflow
        water_exchange += inflow - flow
        through += flow
        # Shallow flood shear peaks at the waterline and decays into the bed.
        edge = np.exp(-np.abs(z - stage) / np.where(wet, 0.34, 0.105))
        shear = velocity * edge * np.minimum(1.0, slope * 20.0)
        shear[frozen] = 0.0
        power = flow * np.minimum(slope, 1.5)
        capacity = (0.47 * power + 0.005 * shear * min(1.0, 0.1 / cell)) / substeps
        cut = capacity * 0.19 * (1 - hard) * np.exp(-24 * (fine + gravel))
        if regional:
            cut *= 2.0
        bed -= cut
        coarse = cut * gravel_fraction
        fine += cut - coarse
        gravel += coarse
        scour += cut
        # Grains settle in the receiving cell and can be entrained again.
        for pool, amount in (
            (fine, capacity),
            (gravel, 0.34 * np.maximum(capacity - 0.002, 0.0)),
        ):
            flux = np.minimum(0.45 * pool, amount)
            pool -= flux
            deposit = incoming(flux)
            pool += deposit
            sediment_exchange += deposit - flux
            load += flux
    return dict(
        z=bed + fine + gravel,
        bedrock=bed,
        fines=fine,
        gravel=gravel,
        pre_rain=z0,
        rain_input=received,
        runoff=through,
        infiltrated=soaked,
        to_water=drained,
        ponded=depth,
        hydraulic_load=load,
        water_exchange=water_exchange,
        sediment_exchange=sediment_exchange,
        incision=scour,
    )
