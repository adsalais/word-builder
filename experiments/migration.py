"""Deterministic bend migration on atlas reaches. Coordinates in metres."""

import numpy as np
from refine import interpolate
from bank_cycle import BankCycle, bank_shape as bank_shape

FLOODS = (0.7, 1.35, 0.8, 1.8, 0.65, 1.12, 1.55, 0.92)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def smooth(values, r):
    out = values.copy()
    for _ in range(r):
        out[1:-1] = 0.25 * (out[:-2] + 2 * out[1:-1] + out[2:])
    return out


def history(
    world,
    points,
    floods=FLOODS,
    feedback=True,
    records=None,
    corrections=None,
    inlet=None,
):
    """Fixed stations and normal offsets. Solve the whole reach, never a clipped fragment."""
    t = np.linspace(0, 1, 65)
    base = np.array(
        [np.interp(t, np.linspace(0, 1, len(points)), c) for c in points.T]
    ).T
    xy = base[:, :2]
    width, depth, stage, volume = base[:, 2:].T
    tangent = unit(np.gradient(xy, axis=0))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))

    def field(name, p):
        return interpolate(
            world.data[name], p[:, 0] / world.h - 0.5, p[:, 1] / world.h - 0.5
        )

    relief = np.maximum(0, (stage[0] - stage[-1]) / np.linalg.norm(xy[-1] - xy[0]))
    slope_limit = 1 / (1 + (relief / 0.014) ** 2)
    # Pin two segments at either end, including the junction tangent.
    taper = np.clip(np.minimum(t, 1 - t) * 8 - 0.25, 0, 1)
    corridor = taper * np.minimum(85.0, 1.25 * width) * slope_limit
    offset = np.zeros_like(width)
    bar = np.zeros_like(width)
    states = []
    hard = (
        1 - np.clip(field("erodibility", xy) / 1.7, 0.04, 0.96)
        if "erodibility" in world.data
        else np.full(len(base), 0.45)
    )
    cycle = BankCycle(
        base, hard, field("mat_fines", xy) if "mat_fines" in world.data else None
    )
    if corrections is not None:
        corrections.append(None)
    # PERF (Rust): Short station arrays may favour batched reaches over per-reach
    # parallel jobs. Measure both before introducing a task scheduler.
    for step in (0.0, *floods):
        if step:
            curve = xy + normal * offset[:, None]
            direction = unit(np.gradient(curve, axis=0))
            ds = np.maximum(1, np.linalg.norm(np.gradient(curve, axis=0), axis=1))
            curvature = (np.gradient(direction, axis=0) * normal).sum(axis=1) / ds
            # Maximum bank attack lags the bend. Smooth over several stations.
            bend = smooth(curvature * width, 6)
            force = -0.35 * bend - 0.65 * np.interp(t - 2 / 64, t, bend)
            bank = curve + normal * (np.sign(force) * width * 0.5)[:, None]
            rock = (
                field("erodibility", bank)
                if "erodibility" in world.data
                else np.ones_like(width)
            )
            cover = field("sediment", bank)
            bluff = np.maximum(0, field("z", bank) - stage)
            strength = np.clip(
                0.26 * rock + 0.74 * (1 - np.exp(-cover / 4)), 0.07, 1
            ) / (1 + bluff / 35)
            speed = volume / 31557600 / np.maximum(0.05, width * depth * 2 / 3)
            change = cycle.material(offset, np.sign(force), feedback)
            mobility = (
                np.clip(1 - 1.25 * change, 0.28, 1.65)
                if feedback
                else np.ones_like(width)
            )
            strength *= mobility
            drive = step * strength * np.minimum(1.6, speed / 2)
            move = 0.095 * width * drive * np.tanh(12 * force)
            proposed = smooth(offset + move * taper * slope_limit, 3)
            next_offset = np.clip(proposed, -corridor, corridor)
            # Refuse local folds. Halve the step until every station advances.
            for _ in range(12):
                test = xy + normal * next_offset[:, None]
                if np.all(
                    (np.diff(test, axis=0) * np.diff(xy, axis=0)).sum(axis=1) > 0
                ):
                    break
                next_offset = (next_offset + offset) / 2
            else:
                next_offset = offset
            bar = np.clip(
                0.87 * bar + 1.6 * (next_offset - offset) / np.maximum(width, 1),
                -0.48,
                0.48,
            )
            offset = next_offset
        if len(states):
            load = (0.0, 0.0) if inlet is None else inlet[len(states) - 1]
            log, residual = cycle.advance(offset, bar, step, load)
            if records is not None:
                records.append(
                    dict(
                        **log,
                        mean_mobility=float(mobility.mean()) if step else 1.0,
                        max_offset_m=float(abs(offset).max()),
                    )
                )
            if corrections is not None:
                corrections.append(residual.astype(np.float32))
        p = base.copy()
        p[:, :2] = xy + normal * offset[:, None]
        states.append((p, bar.copy(), offset.copy()))
    return corridor, states
