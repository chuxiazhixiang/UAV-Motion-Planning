"""Independent checks for paths and trajectories, run outside the timing loop."""
from math import comb, hypot

import numpy as np
from numpy.polynomial import polynomial as poly

from path_planner import CLEARANCE
from trajectory_planner import LIMITS


def lower_bound(env, start, goal):
    """Bound path length from below by replacing each disk with an open diameter.

    In these coordinates, x runs from start to goal and the diameters run along y.
    """
    start, goal = np.asarray(start), np.asarray(goal)
    delta = goal - start
    distance = np.linalg.norm(delta[:2])
    if distance == 0:
        return abs(delta[2])
    axis = delta[:2] / distance
    offset = env.cylinders[:, :2] - start[:2]
    x, y = offset @ axis, offset @ [-axis[1], axis[0]]
    r = env.cylinders[:, 3] + CLEARANCE
    # Discarding distant diameters or keeping only one at each x can only relax the bound.
    ids = np.flatnonzero((x > 0) & (x < distance) & (abs(y) < r + 2.5))
    _, unique = np.unique(x[ids], return_index=True)
    ids = ids[unique]
    x, y, r = x[ids], y[ids], r[ids]
    ax = np.r_[0., np.repeat(x, 2), distance]
    ay = np.r_[0., np.column_stack((y - r, y + r)).ravel(), 0.]
    cost = np.full(len(ax), np.inf)
    cost[0] = 0
    for j in range(1, len(ax)):
        prev = np.flatnonzero(ax[:j] < ax[j])
        dx, dy = ax[j] - ax[prev], ay[j] - ay[prev]
        between = (ax[prev, None] < x) & (x < ax[j])
        line = ay[j] + (dy / dx)[:, None] * (x - ax[j])
        blocked = (between & (abs(line - y) < r - 1e-10)).any(axis=1)
        cost[j] = (cost[prev] + np.hypot(dx, dy))[~blocked].min()
    return hypot(cost[-1], delta[2])


def path_metrics(env, path, start, goal):
    p = path.points
    if not np.allclose(p[[0, -1]], [start, goal]) or any(env.is_outside(q) for q in p):
        raise ValueError("Path endpoints do not match or a waypoint lies outside the flight volume.")
    edges = np.diff(p, axis=0)
    length = np.linalg.norm(edges, axis=1).sum()
    c = env.cylinders
    d = edges[:, :2]
    offset = c[:, :2] - p[:-1, None, :2]
    denom = (d*d).sum(1, keepdims=True)
    u = np.divide((d[:, None] * offset).sum(2), denom, out=np.zeros(offset.shape[:2]), where=denom > 0)
    gaps = np.linalg.norm(offset - u.clip(0, 1)[..., None] * d[:, None], axis=-1) - c[:, 3]
    gap = gaps.min(initial=np.inf)
    if gap <= CLEARANCE or abs(length - path.length) > 1e-9:
        raise ValueError("Path violates clearance or its length differs from the reported value.")
    return dict(length_m=length, gap_m=gap, points=len(p), checks=path.checks,
                expanded=path.expanded, passes=path.passes)


def extrema(coeff):
    """Return the endpoints and interior stationary points on [0, 1]."""
    roots = poly.polyroots(poly.polyder(coeff))
    inner = roots.real[(abs(roots.imag) < 1e-6) & (roots.real > 0) & (roots.real < 1)]
    return np.r_[0., inner, 1.]


def squared_norm(matrix):
    return sum(np.convolve(col, col) for col in matrix.T)


def trajectory_metrics(env, points, tr):
    """Check clearance and derivative peaks at segment endpoints and polynomial extrema."""
    c = env.cylinders
    if (len(tr.controls) != len(points) - 1 or len(tr.durations) != len(tr.controls)
            or not np.all(tr.durations > 0)):
        raise ValueError("Expected one segment with positive duration per waypoint pair.")
    gap = np.inf
    box = np.inf
    peaks = np.zeros(3)
    energy = error = continuity = 0.
    previous = np.zeros((2, 3))
    for i, (q, t) in enumerate(zip(tr.controls, tr.durations)):
        xyz = np.array([comb(5, k) * np.diff(q, n=k, axis=0)[0] for k in range(6)])
        ends = poly.polyval([0., 1.], xyz).T
        error = max(error, np.linalg.norm(ends - points[i:i+2], axis=1).max())
        for col, size in zip(xyz.T, env.space_size):
            values = poly.polyval(extrema(col), col)
            box = min(box, values.min(), size - values.max())
        offset = c[:, :2] - q[0, :2]
        gap = min(gap, (np.linalg.norm(offset, axis=1) - c[:, 3]).min(initial=np.inf))
        # The control box bounds the curve. Only solve for roots if a cylinder
        # could be closer than the smallest gap found so far.
        nearest = np.clip(c[:, :2], q[:, :2].min(axis=0), q[:, :2].max(axis=0))
        bound = np.linalg.norm(c[:, :2] - nearest, axis=1) - c[:, 3]
        for cx, cy, _, radius in c[bound < gap + 1e-10]:
            rel = xyz[:, :2].copy()
            rel[0] -= [cx, cy]
            u = extrema(squared_norm(rel))
            gap = min(gap, np.linalg.norm(poly.polyval(u, rel), axis=0).min() - radius)
        d = xyz
        for k in range(3):
            d = poly.polyder(d) / t
            sq = squared_norm(d)
            peaks[k] = max(peaks[k], np.linalg.norm(poly.polyval(extrema(sq), d), axis=0).max())
            if k < 2:
                continuity = max(continuity, np.linalg.norm(d[0] - previous[k]))
                previous[k] = d.sum(axis=0)
            else:
                energy += t * poly.polyval(1., poly.polyint(sq))
    continuity = max(continuity, np.linalg.norm(previous, axis=1).max())
    safe = (gap > CLEARANCE and box >= -1e-9 and max(error, continuity) < 1e-7
            and np.all(peaks <= LIMITS + 1e-7))
    return dict(duration_s=tr.times[-1], jerk_energy=energy, gap_m=gap, box_m=box,
                v_max=peaks[0], a_max=peaks[1], j_max=peaks[2], knot_error_m=error,
                derivative_jump=continuity, safe=bool(safe))
