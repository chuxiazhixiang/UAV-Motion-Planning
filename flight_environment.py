"""Flight volume and cylinder layout for the course simulation."""

import numpy as np


class FlightEnvironment:
    space_size = (20.0, 20.0, 5.0)
    env_width, env_length, env_height = space_size

    def __init__(self, obs_num):
        self._obs_num = obs_num
        self.cylinders = self.generate_random_cylinders(
            self.space_size, obs_num, 0.1, 0.3, 5.0, 5.0
        )

    @staticmethod
    def generate_random_cylinders(space_size, N, min_radius, max_radius,
                                  min_height, max_height, max_tries=100_000):
        """Return non-overlapping cylinders as (x, y, height, radius) in meters."""
        width, length, ceiling = space_size
        cylinders = np.empty((N, 4))
        used = 0
        for _ in range(max_tries):
            if used == N:
                break
            # Draw height even when fixed to match the course generator for a given seed.
            radius, height = np.random.uniform(
                [min_radius, min_height], [max_radius, min(max_height, ceiling)]
            )
            center = np.random.uniform([radius, radius], [width - radius, length - radius])
            others = cylinders[:used]
            separation = np.hypot(*(others[:, :2] - center).T)
            if np.any(separation < radius + others[:, 3]):
                continue
            cylinders[used] = (*center, height, radius)
            used += 1
        if used != N:
            raise RuntimeError("Could not place all cylinders without overlap.")
        return cylinders

    def is_outside(self, point):
        point = np.asarray(point)
        return not np.all((0 <= point) & (point <= self.space_size))

    def is_collide(self, point, epsilon=0.2):
        x, y, z = point
        cylinders = self.cylinders
        gaps = np.linalg.norm(cylinders[:, :2] - [x, y], axis=1)
        return bool(np.any((0 <= z) & (z <= cylinders[:, 2]) & (gaps <= cylinders[:, 3] + epsilon)))

    def set_axes_equal(self, axis):
        axis.set_box_aspect(self.space_size, zoom=1.09)

    def plot_cylinders(self, path=None, *, show=True):
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig, ax = plt.subplots(figsize=(6.3, 4.8), subplot_kw=dict(projection='3d', computed_zorder=False))
        theta = np.linspace(0.0, 2.0 * np.pi, 33)
        unit_ring = np.column_stack((np.cos(theta), np.sin(theta)))
        for x, y, height, radius in self.cylinders:
            ring = [x, y] + radius * unit_ring
            roof = np.column_stack((ring, np.full(len(ring), height)))
            ax.plot_surface(np.tile(ring[:, 0], (2, 1)), np.tile(ring[:, 1], (2, 1)),
                            np.vstack((np.zeros(len(ring)), roof[:, 2])),
                            color="#5890ad", alpha=.24, linewidth=0, shade=False, zorder=1)
            ax.add_collection3d(Poly3DCollection([roof], facecolor="#5b8ca4", alpha=.46, zorder=1))

        if path is not None:
            points = np.asarray(path)
            ax.plot(*points.T, color="white", linewidth=4, zorder=2)
            ax.plot(*points.T, color="#bd4427", linewidth=2.4, label="Planned path", zorder=3)
            ax.scatter(*points[1:-1].T, s=20, color="#bd4427", edgecolor="white",
                       depthshade=False, linewidth=.7, zorder=4)
            ax.scatter(*points[0], color="#007568", s=62, label="Start", edgecolor="white",
                       depthshade=False, zorder=5)
            ax.scatter(*points[-1], color="#212e4a", s=165, marker="*", label="Goal",
                       edgecolor="white", linewidth=.6, depthshade=False, zorder=5)
            ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.07), frameon=False,
                      fontsize=12.5, ncols=3, handlelength=1.5, columnspacing=1.4)
        ticks = np.arange(0, 21, 5)
        ax.set(xlim=(0, self.env_width), ylim=(0, self.env_length), zlim=(0, self.env_height),
               xlabel="x (m)", ylabel="y (m)", xticks=ticks, yticks=ticks,
               zticks=[0, 2.5, 5])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((.975, .983, .992, 1.))
        ax.tick_params(pad=1, labelsize=12)
        ax.xaxis.label.set_size(13)
        ax.yaxis.label.set_size(13)
        self.set_axes_equal(ax)
        ax.view_init(elev=34, azim=-58)
        ax.set_proj_type("ortho")
        ax.text2D(1.22, .57, "z (m)", rotation=90, fontsize=13, va="center", transform=ax.transAxes)
        fig.subplots_adjust(left=0., bottom=.02, right=1., top=.94)
        if show:
            plt.show()
        return fig, ax
