"""在连续净空和导数限值下联合选择航点速度与分段时长。"""

from dataclasses import dataclass
from functools import cache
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


@cache
def _subdivision_matrix(count):
    # 细分只对控制点做线性组合，各候选时长共用同一组系数。
    pieces = [np.eye(count)]
    for _ in range(4):
        pieces = [half for piece in pieces for half in subdivide(piece)]
    return np.vstack(pieces)


def _derivative_bounds(controls, duration):
    bounds = []
    duration = np.asarray(duration)[..., None, None]
    for _ in range(3):
        controls = (controls.shape[-2] - 1) * np.diff(controls, axis=-2) / duration
        divided = _subdivision_matrix(controls.shape[-2]) @ controls
        squared_norm = np.einsum("...i,...i->...", divided, divided)
        bounds.append(np.sqrt(squared_norm.max(axis=-1)))
    return np.stack(bounds, axis=-1)


@dataclass
class Trajectory:
    controls: np.ndarray
    durations: np.ndarray
    knot_times: np.ndarray
    clearance_lower_bound: float
    derivative_bounds: np.ndarray
    tangent_gain: float
    time_scale: float
    time_trials: int
    velocity_scale: float = 1.0
    clearance_trials: int = 0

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


def _knot_velocities(points, durations, gain):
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
    return velocity


def _control_points(a, b, velocity_a, velocity_b, duration):
    outgoing = np.asarray(duration)[..., None] * velocity_a / 5.0
    incoming = np.asarray(duration)[..., None] * velocity_b / 5.0
    # 两端控制点间距由共享速度决定，二阶差分为零，得到 C² 连接。
    return np.stack((a, a + outgoing, a + 2.0 * outgoing,
                     b - 2.0 * incoming, b - incoming, b), axis=-2)


def _joint_timing(scene, points, lengths, velocities, initial, limits, epsilon):
    # 用 h = gT 表示几何。固定 h 时只需把各阶导数乘 g^j。
    floor = lengths / limits[0]
    ceiling = 2.0 * initial
    progress = np.einsum("ij,ij->i", velocities[:-1] + velocities[1:], np.diff(points, axis=0))
    chord_time = np.divide(2.0 * lengths**2, progress, out=initial.copy(), where=progress > 0)
    grid = np.geomspace(floor, ceiling, 36).T
    reference = np.sort(np.column_stack((grid, initial, np.clip(chord_time, floor, ceiling))), axis=1)
    shape = reference.shape + (3,)
    a = np.broadcast_to(points[:-1, None], shape)
    b = np.broadcast_to(points[1:, None], shape)
    polygons = _control_points(a, b, velocities[:-1, None], velocities[1:, None], reference)
    upper = _derivative_bounds(polygons, reference)
    orders = np.arange(1, 4)
    with np.errstate(divide="ignore"):
        capacity = np.min((limits / upper)**(1.0 / orders), axis=-1) * (1.0 - 1e-12)

    clearances = np.full(reference.shape, np.nan)
    segments = np.arange(len(lengths))
    checks = 0
    while True:
        gain_limit = capacity.max(axis=1).min()
        gains = np.unique(capacity[(capacity > 0) & (capacity <= gain_limit)])
        if not gains.size:
            return None
        # 在每个可行增益下，取各段最短的参考时长。
        picks = np.vstack([np.searchsorted(np.maximum.accumulate(row), gains) for row in capacity])
        totals = reference[segments[:, None], picks].sum(axis=0) / gains
        best = int(np.argmin(totals))
        if totals[best] >= initial.sum():
            return None
        gain = float(gains[best])
        choice = picks[:, best]
        for i, k in zip(segments, choice):
            if not np.isnan(clearances[i, k]):
                continue
            checks += 1
            clearance = _clearance_certificate(scene, polygons[i, k], epsilon, 14)
            if clearance is None:
                capacity[i, k] = 0.0
                break
            clearances[i, k] = clearance
        else:
            indices = (segments, choice)
            return (polygons[indices], reference[indices] / gain, clearances[indices],
                    upper[indices] * gain**orders, reference.size, gain, checks)


def generate_trajectory(scene, points, *, epsilon=0.20, tangent_gain=1.0,
                        limits=(2.5, 2.0, 8.0), segment_steps=10, optimize_velocity=True):
    """默认联合分配速度和时间，关闭 optimize_velocity 可复算固定速度基线。"""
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
        velocities = _knot_velocities(points, durations, gain)
        polygons = _control_points(points[:-1], points[1:], velocities[:-1], velocities[1:], durations)
        certificates = [_clearance_certificate(scene, c, epsilon, 14) for c in polygons]
        if all(c is not None for c in certificates):
            break
    else:
        raise RuntimeError("拟合轨迹未通过连续净空检查。")

    orders = np.arange(1, 4)
    bounds = _derivative_bounds(polygons, durations)
    # 统一拉伸时间保持几何曲线，并以 1/scale^k 压缩 k 阶导数。
    scale = max(1.0, float(np.max((bounds / limits)**(1.0 / orders)))) * (1.0 + 1e-12)
    durations *= scale
    velocities /= scale
    bounds /= scale**orders

    if segment_steps > 0 and optimize_velocity:
        joint = _joint_timing(scene, points, lengths, velocities, durations, limits, epsilon)
        if joint is not None:
            polygons, durations, certificates, bounds, trials, gain_scale, checks = joint
            return Trajectory(polygons, durations, np.r_[0.0, np.cumsum(durations)],
                              min(certificates), bounds.max(axis=0), gain, scale,
                              trials, gain_scale, checks)

    trials = 0
    for i, lower in enumerate(lengths / limits[0]):
        # 缩短一段只改变该段的控制点，共享航点的物理速度保持不变。
        for _ in range(segment_steps):
            if durations[i] - lower < 0.002:
                break
            trial = (durations[i] + lower) / 2.0
            trials += 1
            controls = _control_points(points[i], points[i + 1], velocities[i], velocities[i + 1], trial)
            peak = _derivative_bounds(controls, trial)
            if np.any(peak > limits):
                lower = trial
                continue
            clearance = _clearance_certificate(scene, controls, epsilon, 14)
            if clearance is None:
                lower = trial
                continue
            # 高端始终保有可行证书，两类约束通过后才替换原段。
            durations[i], polygons[i], bounds[i], certificates[i] = trial, controls, peak, clearance

    return Trajectory(
        polygons, durations, np.r_[0.0, np.cumsum(durations)],
        min(certificates), bounds.max(axis=0), gain, scale, trials,
    )
