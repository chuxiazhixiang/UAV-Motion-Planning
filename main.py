"""课程环境的路径与轨迹规划入口。"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from path_planner import CylinderMap, plan_path
from trajectory_generator import generate_trajectory

SEED = 42
START = (1, 2, 0)
GOAL = (18, 18, 3)
OBSTACLES = 50


def course_environment(seed=SEED):
    from flight_environment import FlightEnvironment

    np.random.seed(seed)
    return FlightEnvironment(OBSTACLES)


def result_figures(env, points, trajectory):
    import matplotlib.pyplot as plt

    path_figure, _ = env.plot_cylinders(points, show=False)
    times = trajectory.sample_times()
    positions = trajectory.evaluate(times)
    trajectory_figure, axes = plt.subplots(3, 1, figsize=(7.2, 5.2), sharex=True,
                                           layout="constrained")
    for coordinate, ax, samples, knots in zip("xyz", axes, positions.T, points.T):
        ax.plot(times, samples, color="#0f675f", linewidth=1.9, label="Quintic trajectory")
        ax.scatter(trajectory.knot_times, knots, color="#b64036", s=17, zorder=3, label="Waypoints")
        ax.set_ylabel(f"{coordinate} (m)")
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    axes[-1].set_xlabel("Time (s)")
    return path_figure, trajectory_figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="save both figures instead of opening windows")
    args = parser.parse_args(argv)
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = course_environment()
    scene = CylinderMap.from_environment(env)
    path = plan_path(scene, START, GOAL)
    trajectory = generate_trajectory(scene, path.points)
    figures = result_figures(env, path.points, trajectory)
    print(f"Length: {path.length:.6f} m  |  Waypoints: {len(path.points)}  "
          f"|  Duration: {trajectory.knot_times[-1]:.6f} s")

    if args.no_show:
        output = Path(__file__).resolve().parent / "results"
        output.mkdir(exist_ok=True)
        for figure, filename in zip(figures, ("path.png", "trajectory.png")):
            figure.savefig(output / filename, dpi=180)
            plt.close(figure)
    else:
        plt.show()


if __name__ == "__main__":
    main()
