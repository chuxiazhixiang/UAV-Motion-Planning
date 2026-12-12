"""在贯穿飞行高度的圆柱之间搜索最短折线。"""

from dataclasses import dataclass
import heapq
import math

import numpy as np


@dataclass(frozen=True)
class CylinderMap:
    size: np.ndarray
    centers: np.ndarray
    radii: np.ndarray

    @classmethod
    def from_environment(cls, env):
        size = np.asarray(env.space_size, dtype=float)
        cylinders = np.asarray(env.cylinders, dtype=float).reshape(-1, 4)
        if np.any(cylinders[:, 2] < size[2]):
            raise ValueError("平面约化要求所有圆柱贯穿工作空间高度。")
        return cls(size, cylinders[:, :2], cylinders[:, 3])

    def segment_clearances(self, start, ends):
        """将圆心投影到线段，批量求距实体圆柱面的净空。"""
        vectors = np.atleast_2d(ends) - start
        offsets = self.centers - start
        dot = np.einsum("ij,kj->ik", vectors, offsets)
        lengths_sq = np.einsum("ij,ij->i", vectors, vectors)
        safe_denominator = np.where(lengths_sq > 0, lengths_sq, 1.0)
        t = np.clip(dot / safe_denominator[:, None], 0.0, 1.0)
        dx = offsets[:, 0] - t * vectors[:, None, 0]
        dy = offsets[:, 1] - t * vectors[:, None, 1]
        return np.hypot(dx, dy) - self.radii

    def contains(self, points):
        return np.all((points >= 0) & (points <= self.size))

    def path_clearance(self, points):
        """计算折线各段到实体柱面的最小距离。"""
        xy = np.asarray(points, dtype=float)[:, :2]
        if len(xy) == 1:
            return float(self.segment_clearances(xy[0], xy[0]).min(initial=np.inf))
        return min(
            float(self.segment_clearances(a, b).min(initial=np.inf))
            for a, b in zip(xy, xy[1:])
        )


@dataclass
class PathResult:
    points: np.ndarray
    length: float
    clearance: float
    vertices: int
    expanded: int
    visibility_tests: int
    searched_vertices: int = 0
    searches: int = 0


def _vertices(scene, start, goal, sides, clearance):
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    unit_vectors = np.column_stack((np.cos(angles), np.sin(angles)))
    # 取外接多边形顶点，避免同一圆周上相邻采样点的连线侵入膨胀圆。
    ring_radius = (scene.radii + clearance) / np.cos(np.pi / sides) + 1e-9
    rings = scene.centers[:, None, :] + ring_radius[:, None, None] * unit_vectors
    x_max, y_max = scene.size[:2]
    corners = np.array([[0.0, 0.0], [x_max, 0.0], [0.0, y_max], [x_max, y_max]])
    candidates = np.vstack((rings.reshape(-1, 2), corners))
    candidates = candidates[np.all((candidates >= 0.0) & (candidates <= scene.size[:2]), axis=1)]
    dx = candidates[:, 0, None] - scene.centers[:, 0]
    dy = candidates[:, 1, None] - scene.centers[:, 1]
    free = candidates[np.all(dx * dx + dy * dy > (scene.radii + clearance)**2, axis=1)]
    return np.vstack((start, goal, free))


def _search(scene, points, safety, heuristic):
    count = len(points)
    to_goal = np.linalg.norm(points - points[1], axis=1) if heuristic else np.zeros(count)
    distances = np.full(count, np.inf)
    distances[0] = 0.0
    closed = np.zeros(count, dtype=bool)
    predecessor = np.full(count, -1, dtype=int)
    queue = [(float(to_goal[0]), 0.0, 0)]
    expanded, tests = 0, 0
    while queue:
        _, cost, index = heapq.heappop(queue)
        if closed[index]:
            continue
        if index == 1:
            route = [index]
            while route[-1] != 0:
                route.append(int(predecessor[route[-1]]))
            return points[route[::-1]], expanded, tests

        closed[index] = True
        expanded += 1
        candidates = np.flatnonzero(~closed)
        if index == 0:
            candidates = candidates[candidates != 1]
        next_costs = cost + np.linalg.norm(points[candidates] - points[index], axis=1)
        # 仅对可能改写当前最短代价的边做连续碰撞检查。
        improving = next_costs < distances[candidates]
        indices, costs = candidates[improving], next_costs[improving]
        if len(indices) == 0:
            continue

        tests += len(indices)
        safe = np.all(scene.segment_clearances(points[index], points[indices]) > safety, axis=1)
        indices, costs = indices[safe], costs[safe]
        predecessor[indices], distances[indices] = index, costs
        for node, distance in zip(indices, costs):
            heapq.heappush(queue, (float(distance + to_goal[node]), float(distance), int(node)))
    return None, expanded, tests


def _search_with_bound(scene, vertices, safety, heuristic, prune):
    effort = []

    def run(candidates, obstacles):
        path, expanded, tests = _search(obstacles, candidates, safety, heuristic)
        effort.append((len(candidates), expanded, tests))
        return path

    path = None
    if heuristic and prune:
        start, goal = vertices[:2]
        direct = np.linalg.norm(goal - start)

        def via(points):
            return np.linalg.norm(points - start, axis=1) + np.linalg.norm(points - goal, axis=1)

        lower = via(vertices)
        # 椭圆是凸集。若膨胀圆与椭圆相交，圆心的距离和至多比预算多两个半径。
        near = via(scene.centers) - 2 * (scene.radii + safety)

        def search_ellipse(budget):
            mask = near <= budget + 1e-9
            local = CylinderMap(scene.size, scene.centers[mask], scene.radii[mask])
            return run(vertices[lower <= budget + 1e-9], local)

        radius = scene.radii.max() + safety
        for width in (2.0 * radius, 4.0 * radius):
            budget = math.hypot(direct, 2.0 * width)
            path = search_ellipse(budget)
            if path is None:
                continue
            length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
            # 若路线超出试探预算，用其可行上界覆盖全图中所有可能的更短路线。
            if length > budget:
                path = search_ellipse(length)
            break
    if path is None:
        path = run(vertices, scene)
    if path is None:
        raise RuntimeError("当前可见图上没有连接起终点的通路。")
    return path, effort


def plan_path(scene, start, goal, *, sides=24, epsilon=0.20, reserve=0.02,
              heuristic=True, prune=True):
    """返回离散图最短路与抬升高度，prune=False 用完整图搜索。"""
    if sides < 3 or not np.isfinite([epsilon, reserve]).all() or min(epsilon, reserve) < 0:
        raise ValueError("每圈至少取三个采样点，净空参数必须有限且非负。")
    a, b = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if a.shape != (3,) or b.shape != (3,) or not scene.contains(np.stack((a, b))):
        raise ValueError("起点和终点应为工作空间内的三维坐标。")
    endpoints = np.stack((a[:2], b[:2]))
    gaps = np.linalg.norm(endpoints[:, None] - scene.centers, axis=2) - scene.radii
    slack = gaps.min(initial=np.inf) - epsilon
    if slack <= 0:
        raise ValueError("起点或终点不满足规划净空。")
    # 折线为后续平滑留出余量。端点空间不足时减小余量，轨迹净空要求不变。
    safety = epsilon + min(reserve, 0.75 * slack)

    direct_clearance = float(scene.segment_clearances(a[:2], b[:2]).min(initial=np.inf))
    if direct_clearance > safety:
        path = np.vstack((a, b)) if np.any(a != b) else a[None, :]
        return PathResult(path, float(np.linalg.norm(b - a)), direct_clearance, len(path), 0, 1, 0, 0)

    vertices = _vertices(scene, a[:2], b[:2], sides, safety)
    xy, effort = _search_with_bound(scene, vertices, safety, heuristic, prune)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    altitude = a[2] + (b[2] - a[2]) * arc / arc[-1]
    path = np.column_stack((xy, altitude))
    path[[0, -1]] = np.stack((a, b))
    return PathResult(
        path, math.hypot(arc[-1], b[2] - a[2]), scene.path_clearance(path),
        len(vertices), sum(row[1] for row in effort), 1 + sum(row[2] for row in effort),
        max(row[0] for row in effort), len(effort),
    )
