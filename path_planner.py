"""Visibility graph search in the horizontal plane for full-height cylinders."""
from dataclasses import dataclass
import heapq
import math

import numpy as np

CLEARANCE = 0.20
RESERVE = 0.01
SIDES = 16


@dataclass
class Path:
    points: np.ndarray
    length: float
    expanded: int
    checks: int
    passes: int


def gaps(points, centers, radii):
    dx = points[:, 0, None] - centers[:, 0]
    dy = points[:, 1, None] - centers[:, 1]
    return np.sqrt(dx * dx + dy * dy) - radii


def visible(start, ends, centers, radii):
    """Test segments whose endpoints already lie outside the inflated disks."""
    dx, dy = (ends - start).T[:, :, None]
    x, y = (centers - start).T
    square = dx * dx + dy * dy
    dot = dx * x + dy * y
    cross = dx * y - dy * x
    # Only projections inside the segment can give a closer point than either end.
    hit = (dot > 0) & (dot < square) & (cross * cross <= square * radii**2)
    return ~np.any(hit, axis=1)


def geometry(env, start, goal):
    ends = np.array([start, goal], dtype=float)
    if any(env.is_outside(p) for p in ends):
        raise ValueError("Start or goal lies outside the flight volume.")
    if np.any(env.cylinders[:, 2] < env.env_height):
        raise ValueError("Planar search requires full-height cylinders.")
    centers, radii = env.cylinders[:, :2], env.cylinders[:, 3]
    slack = gaps(ends, centers, radii).min(initial=np.inf) - CLEARANCE
    if slack <= 0:
        raise ValueError("Start or goal violates the clearance requirement.")
    # Leave room for smoothing without excluding either endpoint.
    return ends, centers, radii + CLEARANCE + min(RESERVE, slack / 2)


def lift(xy, ends):
    """Distribute the altitude change at a constant slope along the planar path."""
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if arc[-1] == 0:
        return ends.copy(), float(np.linalg.norm(ends[1] - ends[0]))
    dz = ends[1, 2] - ends[0, 2]
    points = np.column_stack((xy, ends[0, 2] + arc / arc[-1] * dz))
    points[[0, -1]] = ends
    return points, math.hypot(arc[-1], dz)


def astar(nodes, centers, radii, budget=np.inf, neighbors=None):
    """Search from node 0 to node 1 with a planar length budget in meters."""
    h = np.linalg.norm(nodes - nodes[1], axis=1)
    cost = np.full(len(nodes), np.inf)
    cost[0] = 0.
    closed = np.zeros(len(nodes), dtype=bool)
    parent = np.full(len(nodes), -1)
    queue = [(h[0], 0., 0)]
    expanded = checks = 0
    while queue:
        _, g, i = heapq.heappop(queue)
        if closed[i]:
            continue
        if i == 1:
            path = [i]
            while path[-1]:
                path.append(parent[path[-1]])
            return nodes[path[::-1]], expanded, checks
        closed[i] = True
        expanded += 1
        if neighbors is None:
            ids = np.flatnonzero(~closed)
        else:
            ids = neighbors[i]
            ids = ids[~closed[ids]]
        new = g + np.linalg.norm(nodes[ids] - nodes[i], axis=1)
        # Skip visibility tests for edges that cannot improve a feasible route.
        useful = (new < cost[ids]) & (new + h[ids] <= budget)
        ids, new = ids[useful], new[useful]
        if not len(ids):
            continue
        checks += len(ids)
        safe = visible(nodes[i], nodes[ids], centers, radii)
        ids, new = ids[safe], new[safe]
        parent[ids], cost[ids] = i, new
        for j, length in zip(ids, new):
            heapq.heappush(queue, (length + h[j], length, j))
    return None, expanded, checks


def plan(env, start, goal, *, bounded=True, sides=SIDES):
    """Find the shortest route on the sampled visibility graph and restore altitude."""
    ends, centers, radii = geometry(env, start, goal)
    s, g = ends[:, :2]
    if visible(s, g[None], centers, radii)[0]:
        return Path(ends, float(np.linalg.norm(ends[1] - ends[0])), 0, 1, 0)
    delta = g - s
    distance = np.linalg.norm(delta)
    axis = delta / distance
    normal = np.array([-axis[1], axis[0]])
    offsets = centers - (s + g) / 2
    along, across = abs(offsets @ axis), abs(offsets @ normal)
    angles = np.arange(sides) * (2 * np.pi / sides)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    # The disk radius is the polygon apothem. Offset the vertices slightly
    # because an exactly tangent edge fails the strict clearance test.
    outer = radii / np.cos(np.pi / sides) + 1e-8
    size = np.asarray(env.space_size[:2])
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) * size
    checks, expanded = 1, 0
    # Start with one disk diameter as the semi-minor axis. Double it twice
    # for wider detours, then fall back to the full graph.
    widths = [2 * radii.max(), 4 * radii.max(), 8 * radii.max(), np.inf] if bounded else [np.inf]
    for attempt, width in enumerate(widths, 1):
        budget = math.hypot(distance, 2 * width) + 1e-10
        # A center outside the ellipse can still contribute a vertex or block an edge.
        near = (along <= budget / 2 + outer) & (across <= width + outer)
        c, r = centers[near], radii[near]
        rings = c[:, None, :] + outer[near, None, None] * directions
        points = np.vstack((rings.reshape(-1, 2), corners))
        inside = ((points >= 0) & (points <= size)).all(axis=1)
        if np.isfinite(budget):
            via = np.linalg.norm(points - s, axis=1) + np.linalg.norm(points - g, axis=1)
            inside &= via <= budget
        points = points[inside]
        free = points[(gaps(points, c, r) > 0).all(axis=1)]
        route, n, m = astar(np.vstack((s, g, free)), c, r, budget)
        expanded += n
        checks += m
        if route is not None:
            points, length = lift(route, ends)
            return Path(points, length, expanded, checks, attempt)
    raise RuntimeError("No route connects the endpoints on this visibility graph.")


def plan_path(env, start, goal):
    """Return an N x 3 array of (x, y, z) waypoints in meters."""
    return plan(env, start, goal).points
