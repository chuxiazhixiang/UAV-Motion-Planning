"""Plot the 3D path and the x, y and z coordinates over time."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import plan_path
from trajectory_planner import plan_trajectory

SEED, OBSTACLES = 42, 100
START, GOAL = (1, 2, 0), (18, 18, 3)


def course_environment(count=OBSTACLES, seed=SEED):
    np.random.seed(seed)
    return FlightEnvironment(count)


def result_figures(env, points, tr):
    import matplotlib.pyplot as plt

    scene, _ = env.plot_cylinders(points, show=False)
    times, xyz = tr.sample()
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.8), sharex=True, layout="constrained")
    for name, ax, values, knots in zip("xyz", axes, xyz.T, points.T):
        ax.plot(times, values, color="#08766e", linewidth=2.2, label="Quintic trajectory")
        ax.scatter(tr.times, knots, facecolor="#fff6ec", edgecolor="#c84927",
                   linewidth=1.6, s=30, zorder=3, label="Waypoints")
        ax.set_ylabel(f"{name} (m)")
        ax.grid(color="#dbe3e7", linewidth=.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=.12, x=.025)
    axes[0].legend(loc="upper left", frameon=False, ncols=2, fontsize=11.5, handlelength=1.55, columnspacing=1.3)
    axes[-1].set_xlabel("Time (s)")
    return scene, fig


def save_figure(fig, directory, name):
    directory.mkdir(exist_ok=True, parents=True)
    for ext in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{ext}", dpi=360, bbox_inches="tight", pad_inches=.07)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true",
                        help="save both figures as PDF and PNG in results/ without opening windows")
    args = parser.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = course_environment()
    points = plan_path(env, START, GOAL)
    trajectory = plan_trajectory(env, points)
    figures = result_figures(env, points, trajectory)
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    print(f"Path: {length:.6f} m   Waypoints: {len(points)}   Duration: {trajectory.times[-1]:.6f} s")
    if args.no_show:
        for fig, name in zip(figures, ("path", "trajectory")):
            save_figure(fig, Path("results"), name)
            plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
