"""Regression tests for the demo, tangent contact, vertical flight and wide detours."""
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import stop, unconstrained
from experiments import wall
from main import START, GOAL, course_environment, result_figures
from path_planner import plan, visible
from trajectory_planner import Trajectory, plan_trajectory, trajectory_clearance
from validation import lower_bound, path_metrics, trajectory_metrics


class PlanningTest(unittest.TestCase):
    def test_visibility(self):
        centers = np.array([[1., 0.]])
        radii = np.array([.5])
        for y, safe in [(0., False), (.5, False), (.501, True)]:
            self.assertEqual(visible(np.array([0., y]), np.array([[2., y]]), centers, radii)[0], safe)

    def test_endpoints_and_vertical_flight(self):
        env = course_environment(0)
        points = plan(env, START, (1, 2, 4)).points
        tr = plan_trajectory(env, points)
        self.assertTrue(trajectory_metrics(env, points, tr)["safe"])
        with self.assertRaises(ValueError):
            plan(env, (-1, 0, 0), GOAL)
        env.cylinders = np.array([[1., 2., 5., .25]])
        with self.assertRaises(ValueError):
            plan(env, START, GOAL)

    def test_barrier(self):
        env = wall()
        full = plan(env, START, GOAL, bounded=False)
        bounded = plan(env, START, GOAL)
        self.assertEqual(bounded.passes, 4)
        self.assertAlmostEqual(full.length, bounded.length, places=10)
        path_metrics(env, bounded, START, GOAL)

    def test_demo(self):
        env = course_environment()
        route = plan(env, START, GOAL)
        self.assertAlmostEqual(route.length, 23.5975299234, places=7)
        self.assertGreaterEqual(route.length, lower_bound(env, START, GOAL))
        q = route.points
        self.assertFalse(trajectory_metrics(env, q, unconstrained(q))["safe"])
        tr = plan_trajectory(env, q)
        result = trajectory_metrics(env, q, tr)
        self.assertTrue(result["safe"])
        self.assertGreater(result["gap_m"], trajectory_clearance(env, q))
        self.assertLess(tr.times[-1], stop(q).times[-1])
        self.assertLess(result["knot_error_m"], 1e-10)
        self.assertLess(result["derivative_jump"], 1e-9)
        with self.assertRaises(ValueError):
            plan_trajectory(env, q, time_count=1)
        with self.assertRaises(ValueError):
            trajectory_metrics(env, q, Trajectory(tr.controls[:-1], tr.durations[:-1]))

        fig, curves = result_figures(env, q, tr)
        self.addCleanup(plt.close, fig)
        self.addCleanup(plt.close, curves)
        self.assertEqual(fig.axes[0].name, "3d")
        self.assertEqual(len(curves.axes), 3)
        for ax, positions in zip(curves.axes, q.T):
            markers = ax.collections[0].get_offsets()
            np.testing.assert_allclose(markers, np.column_stack((tr.times, positions)))
            line = ax.lines[0]
            values = np.interp(tr.times, line.get_xdata(), line.get_ydata())
            np.testing.assert_allclose(positions, values, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
