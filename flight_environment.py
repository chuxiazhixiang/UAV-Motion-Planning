"""按课程给定的几何与随机参数构造三维飞行环境。"""

import numpy as np


class FlightEnvironment:
    space_size = (20.0, 20.0, 5.0)
    env_width, env_length, env_height = space_size

    def __init__(self, obs_num):
        self.cylinders = self.generate_random_cylinders(
            self.space_size, obs_num, 0.1, 0.3, 5.0, 5.0
        )

    @staticmethod
    def generate_random_cylinders(space_size, N, min_radius, max_radius,
                                  min_height, max_height, max_tries=100_000):
        """筒体按半径、高度、中心的顺序采样，拒绝互相重叠的候选。"""
        width, length, ceiling = space_size
        cylinders = np.empty((N, 4))
        used = 0
        for _ in range(max_tries):
            if used == N:
                break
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
            raise RuntimeError("Unable to place all non-overlapping cylinders.")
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
        axis.set_box_aspect(self.space_size)

    def plot_cylinders(self, path=None, *, show=True):
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig, ax = plt.subplots(figsize=(7.2, 4.7), subplot_kw={"projection": "3d"})
        theta = np.linspace(0.0, 2.0 * np.pi, 33)
        unit_ring = np.column_stack((np.cos(theta), np.sin(theta)))
        for x, y, height, radius in self.cylinders:
            ring = [x, y] + radius * unit_ring
            roof = np.column_stack((ring, np.full(len(ring), height)))
            ax.plot_surface(np.tile(ring[:, 0], (2, 1)), np.tile(ring[:, 1], (2, 1)),
                            np.vstack((np.zeros(len(ring)), roof[:, 2])),
                            color="#73a9bf", alpha=0.30, linewidth=0, shade=False)
            ax.add_collection3d(Poly3DCollection([roof], facecolor="#598398", alpha=0.35))

        if path is not None:
            points = np.asarray(path)
            ax.plot(*points.T, color="#b64036", linewidth=2.5, label="Collision-free path")
            ax.scatter(*points[1:-1].T, s=16, color="#b64036", depthshade=False)
            ax.scatter(*points[0], color="#0f675f", s=30, marker="o", label="Start", depthshade=False)
            ax.scatter(*points[-1], color="#23304b", s=45, marker="*", label="Goal", depthshade=False)
            ax.legend(loc="upper left", frameon=False, fontsize=9)
        ax.set(xlim=(0, self.env_width), ylim=(0, self.env_length), zlim=(0, self.env_height),
               xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
               xticks=np.arange(0, self.env_width + 1, 5), yticks=np.arange(0, self.env_length + 1, 5))
        self.set_axes_equal(ax)
        ax.view_init(elev=27, azim=-63)
        fig.subplots_adjust(left=0.04, bottom=0.02, right=0.95, top=0.97)
        if show:
            plt.show()
        return fig, ax
