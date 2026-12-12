"""复现实验。每种方案先预热，随后交替计时。"""

import json
import math
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from numpy.polynomial import Polynomial

from flight_environment import FlightEnvironment
from main import START, GOAL, SEED, OBSTACLES
from path_planner import CylinderMap, plan_path
from trajectory_generator import generate_trajectory

A, B = np.array([START, GOAL], dtype=float)
D = np.linalg.norm(B[:2] - A[:2])
ALONG = (B[:2] - A[:2]) / D
ACROSS = np.array([-ALONG[1], ALONG[0]])
METHODS = ("uniform", "fixed", "joint")


def layouts():
    for count in (50, 100):
        seeds = [SEED, *range(10)] if count == OBSTACLES else range(10)
        for seed in seeds:
            np.random.seed(seed)
            yield count, seed, CylinderMap.from_environment(FlightEnvironment(count))

    # 让一列圆柱横跨起终点连线，迫使路径绕过柱列端部。
    centers = (A[:2] + B[:2]) / 2 + 0.72 * np.arange(-5, 6)[:, None] * ACROSS
    yield 11, None, CylinderMap(np.array(FlightEnvironment.space_size), centers, np.full(11, 0.28))


def length_bound(scene, length, clearance):
    """用横截线上的单侧约束，给出连续路径的长度下界。"""
    dz = B[2] - A[2]
    width = math.sqrt(max(0, length**2 - dz**2 - D**2)) / 2
    x = (scene.centers - A[:2]) @ ALONG
    y = (scene.centers - A[:2]) @ ACROSS
    r = scene.radii + clearance
    active = (x > 0) & (x < D) & (abs(y) + r > width) & (abs(y) - r < width)
    ids = np.flatnonzero(active)
    ids = ids[np.argsort(x[ids])]
    # 删除不满足一阶最优条件的截线只会放松问题，所得值仍是下界。
    while ids.size:
        side = np.sign(y[ids])
        dx = np.diff(np.r_[0, x[ids], D])
        dy = np.diff(np.r_[0, y[ids] - side * r[ids], 0])
        lengths = np.hypot(dx, dy)
        violation = -side * np.diff(dy / lengths)
        if violation.max() <= 0:
            return math.hypot(lengths.sum(), dz)
        ids = np.delete(ids, violation.argmax())
    return math.hypot(D, dz)


def extrema(poly):
    """多项式在单位区间的极值只可能出现在端点或内部驻点。"""
    roots = poly.deriv().roots()
    inside = roots.real[(abs(roots.imag) < 1e-9) & (roots.real > 0) & (roots.real < 1)]
    values = poly(np.r_[0, inside, 1])
    return values.min(), values.max()


def trajectory_metrics(scene, tr):
    # 直接在幂基下求极值，独立核对规划阶段用的凸包界。
    u = Polynomial([0, 1])
    basis = [math.comb(5, k) * u**k * (1 - u)**(5 - k) for k in range(6)]
    gap, peaks, jerk_energy = math.inf, np.zeros(3), 0.0
    for controls, duration in zip(tr.controls, tr.durations):
        xyz = [sum(b * value for b, value in zip(basis, axis)) for axis in controls.T]
        for (cx, cy), radius in zip(scene.centers, scene.radii):
            minimum, _ = extrema((xyz[0] - cx)**2 + (xyz[1] - cy)**2)
            gap = min(gap, math.sqrt(minimum) - radius)
        for order in (1, 2, 3):
            squared = sum((p.deriv(order) / duration**order)**2 for p in xyz)
            _, maximum = extrema(squared)
            peaks[order - 1] = max(peaks[order - 1], math.sqrt(maximum))
            if order == 3:
                jerk_energy += duration * squared.integ()(1)
    assert gap >= tr.clearance_lower_bound - 1e-9
    assert np.all(peaks <= tr.derivative_bounds + 1e-9)
    return dict(minimum_gap=gap, peaks=peaks.tolist(), jerk_rms=math.sqrt(jerk_energy / tr.knot_times[-1]))


def compare(scene, repeats):
    runs = {"full": [], "ellipse": []}
    paths = {}
    for index in range(repeats + 1):
        for name in (("full", "ellipse") if index % 2 else ("ellipse", "full")):
            t0 = perf_counter_ns()
            path = plan_path(scene, A, B, prune=name == "ellipse")
            elapsed = (perf_counter_ns() - t0) / 1e6
            if index:
                runs[name].append(elapsed)
            paths[name] = path

    np.testing.assert_allclose(paths["full"].points, paths["ellipse"].points, rtol=0, atol=1e-10)
    row = {"length": path.length, "clearance": path.clearance, "points": path.points.tolist()}
    for name, result in paths.items():
        row[name] = dict(vertices=result.searched_vertices, expanded=result.expanded,
                         tests=result.visibility_tests, searches=result.searches, ms=runs[name])
    for name in METHODS:
        tr = generate_trajectory(scene, path.points, timing=name)
        np.testing.assert_allclose(tr.evaluate(tr.knot_times), path.points, rtol=0, atol=1e-10)
        assert tr.clearance_lower_bound > 0.2 and np.all(tr.derivative_bounds <= (2.5, 2, 8))
        row[name] = dict(duration=tr.knot_times[-1], segments=tr.durations.tolist(),
                         clearance=tr.clearance_lower_bound, bounds=tr.derivative_bounds.tolist())
        row[name].update(trajectory_metrics(scene, tr))
    return row


def pipeline(scene, repeats):
    # 在同一次调用的路径与轨迹交界处计时，直接测量全流程耗时。
    configs = [("full", "uniform"), ("ellipse", "uniform"), ("ellipse", "fixed"), ("ellipse", "joint")]
    runs = {f"{search}_{method}": [] for search, method in configs}
    for index in range(repeats + 1):
        for search, method in configs:
            start = perf_counter_ns()
            path = plan_path(scene, A, B, prune=search == "ellipse")
            split = perf_counter_ns()
            generate_trajectory(scene, path.points, timing=method)
            end = perf_counter_ns()
            if index:
                runs[f"{search}_{method}"].append(
                    [(split - start) / 1e6, (end - split) / 1e6, (end - start) / 1e6]
                )
        configs.reverse()
    return runs


def main():
    rows = []
    for count, seed, scene in layouts():
        gap = min(scene.path_clearance([p]) for p in (A, B))
        row = dict(count=count, seed=seed, endpoint_gap=gap)
        rows.append(row)
        if gap <= 0.20:
            print(count, seed, "端点净空不足")
            continue
        row.update(compare(scene, repeats=7))
        if seed == SEED:
            row["lower_bounds"] = [length_bound(scene, row["length"], c) for c in (0.20, 0.22)]
            row["pipeline_ms"] = pipeline(scene, repeats=11)
            for label, timings in row["pipeline_ms"].items():
                print(label, "路径、轨迹、全流程耗时中位数 (ms)", np.median(timings, axis=0).round(3))
        print(count, seed, "路径 (m)", round(row["length"], 6),
              "三种通行时间 (s)", [round(float(row[m]["duration"]), 3) for m in METHODS])
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    (output / "benchmark.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
