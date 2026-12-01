"""分段五次 Bézier 轨迹，连续检查净空和导数上界。"""

from dataclasses import dataclass
import math

import numpy as np


def subdivide(controls):
    """在参数中点将 Bézier 曲线分为两段。"""
    level = controls
    left, right = [level[0]], [level[-1]]
    while len(level) > 1:
        level = 0.5 * (level[:-1] + level[1:])
        left.append(level[0])
        right.append(level[-1])
    return np.asarray(left), np.asarray(right[::-1])


def derivative_controls(controls, duration, order):
    for _ in range(order):
        controls = (len(controls) - 1) * np.diff(controls, axis=0) / duration
    return controls


def evaluate_bezier(controls, parameters):
    u = np.asarray(parameters)[:, None]
    degree = len(controls) - 1
    powers = np.arange(degree + 1)
    coefficients = np.array([math.comb(degree, k) for k in powers])
    return (coefficients * u**powers * (1.0 - u)**(degree - powers)) @ controls


def _clearance_certificate(scene, controls, epsilon, depth):
    start = controls[0, :2]
    end = controls[-1, :2]
    chord = end - start
    offsets = controls[:, :2] - start
    length_sq = float(chord @ chord)
    fractions = np.clip(offsets @ chord / length_sq, 0.0, 1.0) if length_sq else 0.0
    corridor = np.linalg.norm(offsets - np.outer(fractions, chord), axis=1).max()
    chord_gap = scene.segment_clearances(start, end).min(initial=np.inf)
    # 曲线位于控制点凸包内，到弦段的距离上界为控制点的最大偏离。
    lower = float(chord_gap - corridor)
    if lower > epsilon + 1e-10 and scene.contains(controls):
        return lower
    if depth == 0:
        return None

    left, right = subdivide(controls)
    midpoint = left[-1]
    if not scene.contains(midpoint):
        return None
    if np.any(scene.segment_clearances(midpoint[:2], midpoint[:2]) <= epsilon):
        return None
    first = _clearance_certificate(scene, left, epsilon, depth - 1)
    if first is None:
        return None
    second = _clearance_certificate(scene, right, epsilon, depth - 1)
    return None if second is None else min(first, second)


def _peak_bound(controls, depth):
    """对导数控制多边形细分，收紧导数范数的连续上界。"""
    if depth == 0:
        return float(np.linalg.norm(controls, axis=1).max())
    left, right = subdivide(controls)
    return max(_peak_bound(left, depth - 1), _peak_bound(right, depth - 1))


@dataclass
class Trajectory:
    controls: np.ndarray
    durations: np.ndarray
    knot_times: np.ndarray
    clearance_lower_bound: float
    derivative_bounds: np.ndarray
    tangent_gain: float
    time_scale: float

    def evaluate(self, times, order=0):
        times = np.atleast_1d(times).astype(float)
        if times.ndim != 1 or not np.all((times >= 0) & (times <= self.knot_times[-1])):
            raise ValueError("采样时刻应位于轨迹的时间范围内。")
        if order not in range(6):
            raise ValueError("五次曲线的求值阶数应为 0 到 5。")
        index = np.searchsorted(self.knot_times[1:], times, side="right")
        index = np.minimum(index, len(self.durations) - 1)
        output = np.empty((len(times), 3))
        for k in np.unique(index):
            selected = index == k
            u = np.clip((times[selected] - self.knot_times[k]) / self.durations[k], 0.0, 1.0)
            controls = derivative_controls(self.controls[k], self.durations[k], order)
            output[selected] = evaluate_bezier(controls, u)
        return output

    def sample_times(self, max_step=0.02):
        """逐段采样，保留每个原始航点的时刻。"""
        if not np.isfinite(max_step) or max_step <= 0:
            raise ValueError("采样步长应为有限的正数。")
        parts = [
            np.linspace(left, right, max(1, math.ceil(duration / max_step)) + 1)[:-1]
            for left, right, duration in zip(self.knot_times, self.knot_times[1:], self.durations)
        ]
        return np.r_[np.concatenate(parts), self.knot_times[-1]]

def _control_polygons(points, durations, gain):
    displacements = np.diff(points, axis=0)
    lengths = np.linalg.norm(displacements, axis=1)
    directions = displacements / lengths[:, None]
    # 让中间航点沿相邻两段的角平分方向穿过。
    tangent = directions[:-1] + directions[1:]
    tangent_norms = np.linalg.norm(tangent, axis=1)
    tangent /= np.where(tangent_norms > 0.0, tangent_norms, 1.0)[:, None]
    segment_speeds = lengths / durations
    speed = gain * np.minimum(segment_speeds[:-1], segment_speeds[1:])

    velocity = np.zeros_like(points)
    velocity[1:-1] = speed[:, None] * tangent
    outgoing = durations[:, None] * velocity[:-1] / 5.0
    incoming = durations[:, None] * velocity[1:] / 5.0
    a, b = points[:-1], points[1:]
    # 两端控制点间距由共享速度决定，二阶差分为零，得到 C² 连接。
    return np.stack((a, a + outgoing, a + 2.0 * outgoing,
                     b - 2.0 * incoming, b - incoming, b), axis=1)


def generate_trajectory(scene, points, *, epsilon=0.20, tangent_gain=1.0,
                        limits=(2.5, 2.0, 8.0)):
    """逐点插值并限制速度、加速度和加加速度。"""
    points = np.asarray(points, dtype=float)
    limits = np.asarray(limits, dtype=float)
    if len(points) < 2 or not scene.contains(points):
        raise ValueError("至少需要两个位于工作空间内的航点。")
    if not 0 <= tangent_gain <= 1 or not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("切向增益应在 [0, 1] 内，净空应有限且非负。")
    if limits.shape != (3,) or not np.all(np.isfinite(limits) & (limits > 0)):
        raise ValueError("速度、加速度及加加速度上限应为有限的正数。")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(lengths == 0):
        raise ValueError("相邻航点应有间距。")
    if scene.path_clearance(points) <= epsilon:
        raise ValueError("参考折线未达到圆柱净空要求。")
    # 给过短的段留出过点时间，再按实际导数统一缩放。
    durations = np.maximum(lengths / 1.5, 0.45)
    gains = [tangent_gain * 0.5**i for i in range(7)] + [0.0] if tangent_gain else [0.0]
    for gain in gains:
        polygons = _control_polygons(points, durations, gain)
        certificates = [_clearance_certificate(scene, c, epsilon, 14) for c in polygons]
        if all(c is not None for c in certificates):
            break
    else:
        raise RuntimeError("拟合轨迹未通过连续净空检查。")

    orders = np.arange(1, 4)
    static_bounds = np.array([
        max(_peak_bound(derivative_controls(c, t, order), 4) for c, t in zip(polygons, durations))
        for order in orders
    ])
    # 统一拉伸时间保持几何曲线，并以 1/scale^k 压缩 k 阶导数。
    scale = max(1.0, float(np.max((static_bounds / limits)**(1.0 / orders)))) * (1.0 + 1e-12)
    durations = durations * scale
    bounds = static_bounds / scale**orders
    return Trajectory(
        polygons, durations, np.r_[0.0, np.cumsum(durations)],
        min(certificates), bounds, gain, scale,
    )
