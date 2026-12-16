"""Grid paths, line-of-sight shortcuts and two quintic trajectory baselines."""
import numpy as np

from path_planner import Path, astar, gaps, geometry, lift, visible
from trajectory_planner import GRAM, LIMITS, Trajectory, stop_times, subdivision


def grid_plan(env, start, goal, shortcut=False):
    """Run eight-connected A* on a 0.5 m grid with both endpoints on grid nodes."""
    ends, centers, radii = geometry(env, start, goal)
    step = 0.5
    shape = (np.asarray(env.space_size[:2]) / step).astype(int) + 1
    grid = np.indices(shape).reshape(2, -1).T
    free = (gaps(grid * step, centers, radii) > 0).all(axis=1)
    terminals = ends[:, :2] / step
    if not np.all(terminals == np.round(terminals)):
        raise ValueError("Start and goal must lie on grid nodes.")
    free[np.ravel_multi_index(terminals.astype(int).T, shape)] = False
    cells = np.vstack((terminals.astype(int), grid[free]))
    # A one-cell border gives off-grid neighbors the same index as blocked cells.
    index = np.full(shape + 2, -1, dtype=int)
    index[tuple((cells + 1).T)] = np.arange(len(cells))
    offsets = np.indices((3, 3)).reshape(2, -1).T
    ids = index[tuple((cells[:, None] + offsets).T)].T
    neighbors = [row[row >= 0] for row in ids]
    path, expanded, checks = astar(cells * step, centers, radii, neighbors=neighbors)
    if path is None:
        raise RuntimeError("No route connects the endpoints on the grid.")
    if shortcut:
        selected = [0]
        while selected[-1] < len(path) - 1:
            i = selected[-1]
            safe = visible(path[i], path[i + 1:], centers, radii)
            checks += len(safe)
            selected.append(i + 1 + np.flatnonzero(safe)[-1])
        path = path[selected]
    points, length = lift(path, ends)
    return Path(points, length, expanded, checks, 1)


def stop(points):
    """Repeat each endpoint three times for zero velocity and acceleration at every stop."""
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    q = np.repeat(np.stack((points[:-1], points[1:]), axis=1), 3, axis=1)
    return Trajectory(q, stop_times(distance))


def minimum_jerk(points, periods):
    """Fit a minimum-jerk curve for each row of segment durations."""
    # With the segment origin at p0, the columns act on
    # T*v0, T^2*a0, T*v1, T^2*a1 and p1 - p0, respectively.
    transform = np.array([[0, 0, 0, 0, 0], [.2, 0, 0, 0, 0], [.4, .05, 0, 0, 0],
                          [0, 0, -.4, .05, 1], [0, 0, -.2, 0, 1], [0, 0, 0, 0, 1]])
    third = np.diff(transform, n=3, axis=0)
    kernel = third.T @ GRAM @ third
    batches, segments = periods.shape
    scale = periods[..., None] ** np.array([1, 2, 1, 2, 0])
    local = kernel * scale[..., None] * scale[..., None, :] / periods[..., None, None]**5
    # Each segment couples only the velocities and accelerations at its two ends.
    count = 2 * len(points)
    h = np.zeros((batches, count, count))
    rhs = np.zeros((batches, count, 3))
    delta = np.diff(points, axis=0)
    for i, step in enumerate(delta):
        block = slice(2 * i, 2 * i + 4)
        h[:, block, block] += local[:, i, :4, :4]
        rhs[:, block] -= local[:, i, :4, 4, None] * step
    states = np.zeros_like(rhs)
    states[:, 2:-2] = np.linalg.solve(h[:, 2:-2, 2:-2], rhs[:, 2:-2])
    ends = np.repeat(points, 2, axis=0)[1:-1].reshape(segments, 2, 3)
    anchors = np.repeat(ends, 3, axis=1)
    v, acc = states[:, ::2], states[:, 1::2]
    t = periods[..., None]
    offsets = np.zeros((batches, segments, 6, 3))
    offsets[:, :, 1] = t * v[:, :-1] / 5
    offsets[:, :, 2] = 2 * offsets[:, :, 1] + t**2 * acc[:, :-1] / 20
    offsets[:, :, 4] = -t * v[:, 1:] / 5
    offsets[:, :, 3] = 2 * offsets[:, :, 4] + t**2 * acc[:, 1:] / 20
    return anchors, offsets


def rates(polygons, periods):
    # Stretching time by a factor of s scales the j-th derivative by s**(-j).
    scale = np.zeros(len(periods))
    d = polygons
    for j, limit in enumerate(LIMITS, 1):
        d = (6 - j) * np.diff(d, axis=2) / periods[..., None, None]
        controls = subdivision(6 - j) @ d
        peak2 = np.einsum("...i,...i->...", controls, controls).max(axis=(1, 2))
        scale = np.maximum(scale, (peak2 / limit**2)**(.5 / j))
    return scale * (1 + 1e-10)


def candidates(lengths):
    durations = lengths[None, :] ** np.arange(.5, 1.01, .1)[:, None]
    padded = durations.copy()
    padded[:, [0, -1]] *= 1.6
    return np.vstack((durations, padded))


def unconstrained(points):
    """Pick the fastest rescaled minimum-jerk curve without checking clearance."""
    periods = candidates(np.linalg.norm(np.diff(points, axis=0), axis=1))
    anchors, offsets = minimum_jerk(points, periods)
    polygons = anchors + offsets
    t = periods * rates(polygons, periods)[:, None]
    best = t.sum(axis=1).argmin()
    return Trajectory(polygons[best], t[best])
