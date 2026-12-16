"""在相同圆柱和航点上，仅改变过点速率与分段时长的离散精度。"""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from experiments import write_csv
from flight_environment import FlightEnvironment
from trajectory_planner import plan_trajectory
from validation import trajectory_metrics


def study(data):
    cases = json.loads((data / "solutions.json").read_text(encoding="utf-8"))
    batch = [case for case in cases if case["group"] == "batch"]
    if not batch:
        raise ValueError("需要先运行完整的 experiments.py 批量实验")

    # 相邻两组的区间数成整数倍，细网格包含粗网格的节点。
    rows = []
    weight = 0.03
    for k, n in ((5, 8), (9, 22), (17, 43)):
        scores = []
        for case in batch:
            env = FlightEnvironment(0)
            env.cylinders = np.array(case["obstacles"])
            path = np.array(case["paths"]["ellipse"])
            tr = plan_trajectory(env, path, weight=weight, speed_count=k, time_count=n)
            m = trajectory_metrics(env, path, tr)
            cost = m["duration_s"] + weight * m["jerk_energy"]
            scores.append(cost)
            rows.append(dict(cylinders=case["cylinders"], seed=case["seed"],
                             speeds=k, durations=n, cost_s=cost, **m))
        print(f"{k} × {n}，联合代价 {mean(scores):.4f} ± {stdev(scores):.4f} s")
    write_csv(data, "grid_study", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results"))
    study(parser.parse_args().data)
