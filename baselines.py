"""用于对比的栅格搜索、视线剪枝和两类五次多项式轨迹。"""
import numpy as np

from path_planner import Path, astar, gaps, geometry, lift, visible
from trajectory_planner import GRAM, LIMITS, Trajectory, stop_times, subdivision


def grid_plan(env, start, goal, shortcut=False):
    """半米间距的八邻域栅格，起终点须在格点上。"""
    ends, centers, radii = geometry(env, start, goal)
    step = 0.5
    shape = (np.asarray(env.space_size[:2]) / step).astype(int) + 1
    grid = np.indices(shape).reshape(2, -1).T
    free = (gaps(grid * step, centers, radii) > 0).all(axis=1)
    terminals = ends[:, :2] / step
    if not np.all(terminals == np.round(terminals)):
        raise ValueError("端点不在栅格上")
    free[np.ravel_multi_index(terminals.astype(int).T, shape)] = False
    cells = np.vstack((terminals.astype(int), grid[free]))
    # 四周补一圈无效下标，避免边界格点的邻居越界。
    index = np.full(shape + 2, -1, dtype=int)
    index[tuple((cells + 1).T)] = np.arange(len(cells))
    offsets = np.indices((3, 3)).reshape(2, -1).T
    ids = index[tuple((cells[:, None] + offsets).T)].T
    neighbors = [row[row >= 0] for row in ids]
    path, expanded, checks = astar(cells * step, centers, radii, neighbors=neighbors)
    if path is None:
        raise RuntimeError("栅格中没有通路")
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
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    q = np.repeat(np.stack((points[:-1], points[1:]), axis=1), 3, axis=1)
    return Trajectory(q, stop_times(distance))


def minimum_jerk(points, periods):
    """给定每段时长，求一组或多组通过全部航点的最小 jerk 曲线。"""
    # 平移各段起点至原点。五列依次乘 T v0、T² a0、T v1、T² a1、终点位移。
    transform = np.array([[0, 0, 0, 0, 0], [.2, 0, 0, 0, 0], [.4, .05, 0, 0, 0],
                          [0, 0, -.4, .05, 1], [0, 0, -.2, 0, 1], [0, 0, 0, 0, 1]])
    third = np.diff(transform, n=3, axis=0)
    kernel = third.T @ GRAM @ third
    batches, segments = periods.shape
    scale = periods[..., None] ** np.array([1, 2, 1, 2, 0])
    local = kernel * scale[..., None] * scale[..., None, :] / periods[..., None, None]**5
    # 每段只影响相邻两航点的速度和加速度。首尾两点均静止。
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
    # 按同一倍率伸缩时间时，j 阶导数按倍率的 -j 次幂变化。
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
    """仅控制导数上限，未施加避障约束，作为平滑后碰撞的对照。"""
    periods = candidates(np.linalg.norm(np.diff(points, axis=0), axis=1))
    anchors, offsets = minimum_jerk(points, periods)
    polygons = anchors + offsets
    t = periods * rates(polygons, periods)[:, None]
    best = t.sum(axis=1).argmin()
    return Trajectory(polygons[best], t[best])
