"""用航点速度和分段时长规划 C² 连续的五次 Bézier 轨迹。"""
from dataclasses import dataclass
from functools import cache
from math import comb

import numpy as np

from path_planner import CLEARANCE

LIMITS = np.array([2.5, 2.0, 8.0])  # 速度、加速度、加加速度的范数限值
# 二次 Bernstein 基函数两两乘积在 [0,1] 上的积分
GRAM = np.array([[6, 3, 1], [3, 4, 3], [1, 3, 6]]) / 30


def evaluate(controls, u):
    """以归一化时间 u 求一段 Bézier 曲线的值。"""
    n = len(controls) - 1
    u = np.atleast_1d(u)[:, None]
    k = np.arange(n + 1)
    weights = np.array([comb(n, i) for i in k]) * u**k * (1 - u)**(n - k)
    return weights @ controls


@dataclass
class Trajectory:
    controls: np.ndarray
    durations: np.ndarray

    @property
    def times(self):
        return np.r_[0., np.cumsum(self.durations)]

    def sample(self, samples=100):
        u = np.linspace(0, 1, samples, endpoint=False)
        t = self.times
        times = (t[:-1, None] + self.durations[:, None] * u).ravel()
        xyz = np.vstack([evaluate(q, u) for q in self.controls])
        return np.r_[times, t[-1]], np.vstack((xyz, self.controls[-1, -1]))


@cache
def subdivision(n):
    """将导数曲线均分成八段的线性变换，去掉重复的分界点。"""
    parts = np.eye(n)[None]
    for _ in range(3):
        levels = [parts]
        for _ in range(n - 1):
            p = levels[-1]
            levels.append((p[:, 1:] + p[:, :-1]) / 2)
        left = np.stack([p[:, 0] for p in levels], axis=1)
        right = np.stack([p[:, -1] for p in levels[::-1]], axis=1)
        parts = np.stack((left, right), axis=1).reshape(-1, n, n)
    return np.vstack((parts[:, :-1].reshape(-1, n), parts[-1, -1]))


def stop_times(lengths):
    """逐点静止的五次直线插值有解析峰值，给出可行的时长上界。"""
    v, a, j = LIMITS
    return np.maximum.reduce([1.875 * lengths / v, np.sqrt(10 * lengths / (np.sqrt(3) * a)),
                              np.cbrt(60 * lengths / j)])


def costs(delta, lengths, velocity, periods, weight):
    """按段并行计算转移代价。前三维下标依次是段号、入口和出口速度编号。"""
    m, n = periods.shape
    k = velocity.shape[1]
    speeds = np.linspace(0., LIMITS[0], k)
    mask = periods[:, :, None, None] * (speeds[:, None] + speeds) <= 2.5 * lengths[:, None, None, None]
    mask[0, :, 1:, :] = False
    mask[-1, :, :, 1:] = False
    seg, slot, left, right = np.nonzero(mask)
    t = periods[seg, slot]
    a, b = velocity[seg, left], velocity[seg + 1, right]
    mid = 5 * delta[seg] / t[:, None] - 2 * (a + b)
    # 两端 jerk 超限即可淘汰，避免对这部分曲线做细分。
    bound = (LIMITS[2] * t**2 / 12)**2
    keep = (((mid - a)**2).sum(1) <= bound) & (((mid - b)**2).sum(1) <= bound)
    d = np.stack((a, a, mid, b, b), axis=1)
    seg, slot, left, right, t, d = (v[keep] for v in (seg, slot, left, right, t, d))
    for order, limit in enumerate(LIMITS, 1):
        if order > 1:
            d = (6 - order) * np.diff(d, axis=1) / t[:, None, None]
        hull = subdivision(6 - order) @ d
        keep = np.einsum("...i,...i->...", hull, hull).max(axis=-1) <= limit**2 * (1 + 1e-12)
        seg, slot, left, right, t, d = (v[keep] for v in (seg, slot, left, right, t, d))
    energy = t * np.sum((GRAM @ d) * d, axis=(1, 2))
    cost = np.full((m, k, k, n), np.inf)
    cost[seg, left, right, slot] = t + weight * energy
    stop = periods[:, -1]
    cost[:, 0, 0, -1] = stop + weight * 720 * lengths**2 / stop**5
    return cost


def best_chain(cost):
    """对每对速度先选时长，再从静止出发逐层递推，终点也取静止状态。"""
    total = np.full(cost.shape[1], np.inf)
    total[0] = 0.
    parents = []
    for block in cost.min(axis=-1):
        candidate = total[:, None] + block
        parents.append(candidate.argmin(axis=0))
        total = candidate.min(axis=0)
    if not np.isfinite(total[0]):
        raise RuntimeError("没有通过安全检验的速度序列")
    states = np.zeros(len(cost) + 1, dtype=int)
    for i in reversed(range(len(cost))):
        states[i] = parents[i][states[i + 1]]
    slots = cost[np.arange(len(cost)), states[:-1], states[1:]].argmin(axis=-1)
    return states, slots


def split_matrix():
    levels = [np.eye(6)]
    for _ in range(5):
        p = levels[-1]
        levels.append(.5 * (p[1:] + p[:-1]))
    return np.array([[p[0] for p in levels], [p[-1] for p in levels[::-1]]])


SPLIT = split_matrix()


def violation(env, curve, clearance, depth=10, start=0., span=1.):
    """检验整段控制多边形。返回碰撞时刻和圆柱下标，细分到上限仍存疑则拒绝。"""
    xy = curve[:, :2]
    c = env.cylinders[:, :2]
    r = env.cylinders[:, 3] + clearance
    chord = xy[-1] - xy[0]
    square = chord @ chord
    u = np.clip((c - xy[0]) @ chord / square, 0., 1.) if square else np.zeros(len(c))
    normal = xy[0] + u[:, None] * chord - c
    # 法向量从圆心指向弦的最近点，所有控制点须在切线的外侧。
    proj = (xy - xy[0]) @ normal.T
    limit = (normal * (c - xy[0])).sum(axis=1) + r * np.linalg.norm(normal, axis=1)
    if np.all(proj > limit + 1e-12) and np.all((curve >= 0) & (curve <= env.space_size)):
        return None
    mid = start + span / 2
    if depth == 0:
        return mid, None
    left, right = SPLIT @ curve
    hit = np.flatnonzero(((left[-1, :2] - c)**2).sum(1) <= r**2)
    if hit.size:
        return mid, hit[0]
    return (violation(env, left, clearance, depth - 1, start, span / 2)
            or violation(env, right, clearance, depth - 1, mid, span / 2))


def exclude_collisions(cost, u, obstacle, clearance, ends, velocities, periods):
    """复用已知碰撞时刻，排除同一段内在该时刻撞到同一圆柱的其他转移。"""
    def phi(x):
        return x * (1 - x)**3 * (1 + 3 * x)

    a, b, h = np.where(np.isfinite(cost))
    base = ends[0] + (ends[1] - ends[0]) * u**3 * (10 - 15 * u + 6 * u**2)
    offset = phi(u) * velocities[0, a] - phi(1 - u) * velocities[1, b]
    xy = (base + offset * periods[h, None])[:, :2]
    hit = ((xy - obstacle[:2])**2).sum(1) <= (obstacle[3] + clearance)**2
    cost[a[hit], b[hit], h[hit]] = np.inf


def trajectory_clearance(env, points):
    """取折线剩余净空的一半，最多额外留 5 mm。逐点静止轨迹仍然可行。"""
    c = env.cylinders
    edges = np.diff(points[:, :2], axis=0)
    offset = c[:, :2] - points[:-1, None, :2]
    dot = np.einsum("ijk,ik->ij", offset, edges)
    square = np.sum(edges**2, axis=1, keepdims=True)
    ratio = np.divide(dot, square, out=np.zeros_like(dot), where=square > 0)
    distance = np.linalg.norm(offset - ratio.clip(0., 1.)[..., None] * edges[:, None], axis=-1)
    slack = (distance - c[:, 3]).min(initial=np.inf) - CLEARANCE
    if slack <= 0:
        raise ValueError("输入折线与膨胀圆柱相交")
    return CLEARANCE + min(.005, slack / 2)


def plan_trajectory(env, points, *, weight=0.03, speed_count=9, time_count=22):
    """选择安全的过点速度和时长，weight 是 jerk 平方积分的权重。"""
    if time_count < 2 or speed_count < 1:
        raise ValueError("至少需要两档时长和一档速度")
    points = np.asarray(points, dtype=float)
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths <= 0):
        raise ValueError("相邻航点重合")
    clearance = trajectory_clearance(env, points)
    unit = delta / lengths[:, None]
    dirs = np.zeros_like(points)
    dirs[1:-1] = unit[:-1] + unit[1:]
    dirs[1:-1] /= np.maximum(np.linalg.norm(dirs[1:-1], axis=1, keepdims=True), 1e-15)
    velocity = dirs[:, None] * np.linspace(0., LIMITS[0], speed_count)[None, :, None]
    periods = np.geomspace(lengths / LIMITS[0], stop_times(lengths), time_count).T
    cost = costs(delta, lengths, velocity, periods, weight)
    verified = set()
    while True:
        states, slots = best_chain(cost)
        t = periods[np.arange(len(delta)), slots]
        v = velocity[np.arange(len(points)), states]
        x = t[:, None] * v[:-1] / 5
        z = t[:, None] * v[1:] / 5
        p, q = points[:-1], points[1:]
        controls = np.stack((p, p + x, p + 2 * x, q - 2 * z, q - z, q), axis=1)
        # 只检测当前最优链。删去不可行转移后重新递推，已通过的段无需重复检测。
        valid = True
        for i, curve in enumerate(controls):
            key = (i, states[i], states[i + 1], slots[i])
            if key in verified:
                continue
            failure = violation(env, curve, clearance)
            if failure is None:
                verified.add(key)
                continue
            valid = False
            cost[key] = np.inf
            u, obstacle = failure
            if obstacle is not None:
                exclude_collisions(cost[i], u, env.cylinders[obstacle], clearance,
                                   points[i:i + 2], velocity[i:i + 2], periods[i])
        if valid:
            return Trajectory(controls, t)
