"""按地图配对比较路径和轨迹方法，保存每次计时及独立校验结果。"""
import os

# 小型矩阵使用单线程，固定对照实验的线程设置。
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import json
import platform
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter_ns

import numpy as np

from baselines import grid_plan, stop, unconstrained
from flight_environment import FlightEnvironment
from main import START, GOAL, SEED, OBSTACLES, course_environment
from path_planner import plan, SIDES, CLEARANCE, RESERVE
from trajectory_planner import plan_trajectory, trajectory_clearance, LIMITS
from validation import lower_bound, path_metrics, trajectory_metrics

COUNTS = (50, 100, 150)
SEEDS = range(30)


def wall():
    """人工柱列垂直于起终点连线，用来检验椭圆内无解时的行为。"""
    a, b = np.array([START, GOAL])[:, :2]
    direction = (b - a) / np.linalg.norm(b - a)
    normal = np.array([-direction[1], direction[0]])
    centers = (a + b) / 2 + .72 * np.arange(-5, 6)[:, None] * normal
    env = FlightEnvironment(0)
    env.cylinders = np.column_stack((centers, np.full(11, 5.), np.full(11, .28)))
    return env


def layouts(demo_only):
    yield "demo", OBSTACLES, SEED, course_environment()
    if not demo_only:
        yield "wall", 11, "", wall()
        for n in COUNTS:
            for seed in SEEDS:
                yield "batch", n, seed, course_environment(n, seed)


def timed(methods, repeats, raw, case, stage):
    # 每种方法先预热一次。逐轮轮换首个执行的方法，尽量分散运行顺序的影响。
    answers = {}
    for name, fn in methods.items():
        try:
            answers[name] = fn()
        except RuntimeError as error:
            answers[name] = str(error)
    names = [n for n in methods if not isinstance(answers[n], str)]
    times = {name: [] for name in names}
    for run in range(repeats):
        shift = run % len(names)
        for name in names[shift:] + names[:shift]:
            fn = methods[name]
            start = perf_counter_ns()
            fn()
            elapsed = perf_counter_ns() - start
            times[name].append(elapsed / 1e6)
            raw.append(dict(**case, stage=stage, method=name, repeat=run+1, ns=elapsed))
    for name, result in answers.items():
        if isinstance(result, str):
            yield dict(**case, method=name, status=result, ms=""), None
        else:
            yield dict(**case, method=name, status="ok", ms=median(times[name])), result


def compare(env, case, repeats, raw, paths, trajectories, objects):
    lower = lower_bound(env, START, GOAL)
    methods = {
        "grid": lambda: grid_plan(env, START, GOAL),
        "shortcut": lambda: grid_plan(env, START, GOAL, True),
        "full": lambda: plan(env, START, GOAL, bounded=False),
        "ellipse": lambda: plan(env, START, GOAL),
    }
    routes = {}
    for row, route in timed(methods, repeats, raw, case, "path"):
        if route is not None:
            row.update(path_metrics(env, route, START, GOAL), lower_m=lower)
            routes[row["method"]] = route
            assert lower <= route.length + 1e-8
        paths.append(row)
    if "ellipse" not in routes:
        return
    final = routes["ellipse"]
    assert abs(final.length - routes["full"].length) < 1e-8
    points = final.points
    methods = {
        "stop": lambda: stop(points),
        "free": lambda: unconstrained(points),
        "time": lambda: plan_trajectory(env, points, weight=0),
        "balanced": lambda: plan_trajectory(env, points),
    }
    curves = {}
    for row, tr in timed(methods, repeats, raw, case, "trajectory"):
        if tr is not None:
            row.update(trajectory_metrics(env, points, tr))
            if row["method"] != "free":
                assert row["safe"], row
            if row["method"] in ("time", "balanced"):
                row["required_m"] = trajectory_clearance(env, points)
                assert row["gap_m"] > row["required_m"]
            curves[row["method"]] = dict(durations=tr.durations.tolist(), controls=tr.controls.tolist())
        trajectories.append(row)
    objects.append(dict(**case, obstacles=env.cylinders.tolist(),
                        paths={k: v.points.tolist() for k, v in routes.items()}, curves=curves))


def write_csv(output, name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(paths, trajectories):
    """先对同一布局取计时中位数，再在布局之间计算均值和样本标准差。"""
    summary = []
    for stage, rows, metrics in [
        ("path", paths, ["length_m", "points", "checks", "expanded", "ms", "gap_m"]),
        ("trajectory", trajectories, ["duration_s", "jerk_energy", "ms", "gap_m"]),
    ]:
        for n in (*COUNTS, "all"):
            for name in dict.fromkeys(r["method"] for r in rows):
                batch = [r for r in rows if r["group"] == "batch" and r["method"] == name
                         and (n == "all" or r["cylinders"] == n)]
                solved = [r for r in batch if r["status"] == "ok"]
                if not solved:
                    continue
                for metric in metrics:
                    values = [float(r[metric]) for r in solved]
                    summary.append(dict(stage=stage, cylinders=n, method=name, metric=metric,
                                        total=len(batch), solved=len(solved),
                                        valid=sum(str(r.get("safe", True)) == "True" for r in solved),
                                        mean=mean(values), sd=stdev(values) if len(values)>1 else "",
                                        minimum=min(values), maximum=max(values)))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="仅比较固定演示环境")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":")[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    config = dict(python=platform.python_version(), numpy=np.__version__, cpu=cpu, os=platform.system(),
                  repeats=args.repeats, warmup=1, time="perf_counter_ns", statistic="median",
                  start=START, goal=GOAL, demo_seed=SEED, demo_count=OBSTACLES,
                  batch_seeds=[] if args.demo else list(SEEDS), counts=COUNTS,
                  grid_m=.5, sides=SIDES, clearance_m=CLEARANCE, max_reserve_m=RESERVE,
                  max_trajectory_reserve_m=.005, limits=LIMITS.tolist(), speed_count=9, time_count=22, weight=.03)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    cases, raw, paths, trajectories, objects = [], [], [], [], []
    for group, count, seed, env in layouts(args.demo):
        case = dict(group=group, cylinders=count, seed=seed)
        invalid = [s for s, p in zip(("start", "goal"), (START, GOAL)) if env.is_collide(p)]
        cases.append(dict(**case, invalid="+".join(invalid)))
        if invalid:
            continue
        compare(env, case, args.repeats, raw, paths, trajectories, objects)
        print(group, count, seed, flush=True)
    for name, rows in [("cases", cases), ("timings", raw), ("paths", paths), ("trajectories", trajectories)]:
        write_csv(out, name, rows)
    if not args.demo:
        write_csv(out, "summary", summarize(paths, trajectories))
    (out / "solutions.json").write_text(json.dumps(objects))


if __name__ == "__main__":
    main()
