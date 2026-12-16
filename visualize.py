"""Regenerate the report figures from saved experiment results."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import numpy as np

from flight_environment import FlightEnvironment
from main import START, GOAL, result_figures, save_figure
from path_planner import CLEARANCE, RESERVE
from trajectory_planner import Trajectory, evaluate

INK, BLUE, GREEN, ORANGE, GOLD = "#23344e", "#36679a", "#03796e", "#bf4426", "#a96a0a"
LIGHT, EDGE, FILL = "#ebf1f6", "#889fb3", "#94afc4"


def paper_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#e1e7ed", linewidth=.5)
    ax.tick_params(length=2.5, pad=2)


def disks(ax, cylinders, clearance=CLEARANCE):
    for x, y, _, r in cylinders:
        ax.add_patch(Circle((x, y), r + clearance, facecolor=LIGHT, edgecolor=EDGE, lw=.65))
        ax.add_patch(Circle((x, y), r, facecolor=FILL, edgecolor=EDGE, lw=.5))
    ax.set_aspect("equal")


def details(env, paths, curves):
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.47))
    regions = [(6.5, 7, 1.5), (14, 14, 2), (3.75, 4, .75)]
    for i, (ax, (x, y, d)) in enumerate(zip(axes, regions)):
        paper_axes(ax)
        disks(ax, env.cylinders)
        ax.set(xlim=(x-d, x+d), ylim=(y-d, y+d), xlabel="x (m)")
        if i == 0:
            ax.set_ylabel("y (m)")
        if i < 2:
            ax.plot(*paths["grid"][:, :2].T, color=BLUE, lw=1.3, marker=".", ms=3, label="Grid A*")
            ax.plot(*paths["shortcut"][:, :2].T, color=GOLD, ls="--", lw=1.5, label="Shortcut")
        else:
            for name, label, color, style in [("free", "Min. jerk", BLUE, "--"),
                                               ("balanced", "Balanced", GREEN, "-")]:
                _, p = curves[name].sample(400)
                ax.plot(*p[:, :2].T, color=color, lw=1.6, ls=style, label=label)
        ax.plot(*paths["ellipse"][:, :2].T, color=ORANGE, lw=1.3, marker="o", ms=3,
                mec="white", mew=.55, label="Visibility graph")
        ax.set_title(["(a)  Narrow gap", "(b)  Detour", "(c)  Smoothing"][i], fontsize=8.2, pad=4)
    handles = axes[0].lines + axes[2].lines[:2]
    fig.legend(handles, [h.get_label() for h in handles], loc="upper center", frameon=False,
               handlelength=1.8, handletextpad=.45, ncols=5, columnspacing=1.2, fontsize=7.6)
    fig.subplots_adjust(left=.075, right=.99, bottom=.17, top=.77, wspace=.45)
    return fig


def profiles(curves):
    """Plot segments separately so jumps in jerk at waypoints remain visible."""
    fig, axes = plt.subplots(2, 1, figsize=(3.23, 2.70), sharex=True, layout="constrained")
    for method, label, color in [("stop", "Stop", BLUE), ("balanced", "Balanced", GREEN)]:
        tr = curves[method]
        for i, (q, t) in enumerate(zip(tr.controls, tr.durations)):
            u = np.linspace(0, 1, 151)
            for ax, order, k in zip(axes, [1, 3], [5, 60]):
                p = evaluate(k * np.diff(q, n=order, axis=0) / t**order, u)
                ax.plot(tr.times[i] + u*t, np.linalg.norm(p, axis=1), color=color, lw=1.25,
                        ls="--" if method == "stop" else "-", label=label if i == 0 else None)
        v = 5 * (tr.controls[:, 1] - tr.controls[:, 0]) / tr.durations[:, None]
        axes[0].scatter(tr.times, np.r_[np.linalg.norm(v, axis=1), 0], s=11, zorder=5,
                        color=color, edgecolor="white", linewidth=.35)
    for ax, text in zip(axes, ["Speed (m/s)", "Jerk (m/s³)"]):
        paper_axes(ax)
        ax.set_ylabel(text)
        ax.margins(y=.12, x=.02)
    axes[0].legend(ncols=2, frameon=False, loc="lower left", bbox_to_anchor=(0., .96), borderaxespad=0)
    axes[1].set(xlabel="Time (s)", xticks=range(0, 23, 4), yticks=[0, 4, 8])
    return fig


def distribution(directory):
    with (directory / "paths.csv").open(encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["group"] == "batch" and row["status"] == "ok"]
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.46))
    names = ["grid", "shortcut", "full", "ellipse"]
    colors = [BLUE, GOLD, ORANGE, GREEN]
    for ax, key, label in zip(axes, ["length_m", "ms"], ["Length (m)", "Planning time (ms)"]):
        paper_axes(ax)
        for i, method in enumerate(names):
            groups = [[float(r[key]) for r in rows if r["method"] == method and int(r["cylinders"]) == n]
                      for n in (50, 100, 150)]
            color = colors[i]
            positions = np.arange(3) + (i - 1.5)*.185
            ax.boxplot(groups, positions=positions, widths=.145, patch_artist=True,
                       showfliers=True, manage_ticks=False, whis=1.5,
                       medianprops=dict(color=INK, linewidth=1.0),
                       boxprops=dict(facecolor=color, alpha=.72, edgecolor=color, linewidth=.9),
                       flierprops=dict(marker="o", ms=2.4, mec=color, mew=.7),
                       capprops=dict(color=color, lw=.85), whiskerprops=dict(color=color, lw=.85))
        ax.set(xlim=(-.53, 2.53), ylabel=label, xlabel="Number of cylinders")
        ax.set_xticks(range(3), ["50", "100", "150"])
    axes[1].set_yscale("log")
    axes[1].set_ylim(bottom=.02)
    legend = [matplotlib.patches.Patch(facecolor=c, alpha=.8) for c in colors]
    fig.legend(legend, ["Grid A*", "Shortcut", "Full graph", "Ellipse"], loc="upper center",
               frameon=False, ncols=4, handlelength=1.25, handletextpad=.5)
    fig.subplots_adjust(left=.084, bottom=.20, right=.99, top=.82, wspace=.34)
    return fig


def wall_view(case):
    """Rotate the map so the along-track axis points from start to goal."""
    fig, ax = plt.subplots(figsize=(3.22, 1.98), layout="constrained")
    a, b = np.array([START, GOAL])[:, :2]
    axis = (b-a) / np.linalg.norm(b-a)
    rotation = np.array([axis, [-axis[1], axis[0]]]).T
    c = np.array(case["obstacles"])
    c[:, :2] = (c[:, :2] - a) @ rotation
    route = (np.array(case["paths"]["ellipse"])[:, :2] - a) @ rotation
    paper_axes(ax)
    length = np.linalg.norm(b-a)
    for width in (.98, 1.96, 3.92):
        ax.add_patch(Ellipse((length/2, 0), np.hypot(length, 2*width), 2*width,
                             fill=False, ls="--", color=BLUE, lw=.75))
    disks(ax, c, CLEARANCE + RESERVE)
    ax.plot(*route.T, color=ORANGE, lw=1.4, marker=".", ms=3)
    ax.scatter(*route[0], color=GREEN, s=18, zorder=4)
    ax.scatter(*route[-1], color=INK, marker="*", s=36, zorder=4)
    ax.set(xlim=(-1.2, length+1.2), ylim=(-5.1, 5.1), xlabel="Along-track (m)",
           ylabel="Cross-track (m)", yticks=[-4, 0, 4])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results"),
                        help="directory written by experiments.py (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=Path("results/figures"),
                        help="directory for PDF and PNG figures (default: %(default)s)")
    args = parser.parse_args()
    cases = json.loads((args.data / "solutions.json").read_text())
    demo = next(c for c in cases if c["group"] == "demo")
    env = FlightEnvironment(0)
    env.cylinders = np.array(demo["obstacles"])
    paths = {k: np.array(v) for k, v in demo["paths"].items()}
    curves = {k: Trajectory(np.array(v["controls"]), np.array(v["durations"]))
              for k, v in demo["curves"].items()}
    plt.rcParams.update({"pdf.fonttype": 42, "axes.labelcolor": INK, "axes.edgecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    with plt.rc_context({"font.size": 12}):
        scene, position = result_figures(env, paths["ellipse"], curves["balanced"])
        save_figure(scene, args.output, "path")
        save_figure(position, args.output, "trajectory")
    plt.rcParams.update({"font.size": 8, "axes.labelpad": 2, "axes.linewidth": .7})
    save_figure(details(env, paths, curves), args.output, "details")
    save_figure(profiles(curves), args.output, "profiles")
    if len(cases) > 1:
        save_figure(distribution(args.data), args.output, "distribution")
        save_figure(wall_view(next(c for c in cases if c["group"] == "wall")), args.output, "wall")
    plt.close("all")


if __name__ == "__main__":
    main()
