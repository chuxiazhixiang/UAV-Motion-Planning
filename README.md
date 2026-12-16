# UAV-Motion-Planning

This simulation for the Intelligent Mobile Robotics course plans a flight from `(1, 2, 0)` to `(18, 18, 3)` m in a 20 x 20 x 5 m room. The unmanned aerial vehicle (UAV) is modeled as a point mass. It must stay more than 0.20 m from each floor-to-ceiling cylinder.

## Run the demo

Use Python 3.10 or later. From the repository root, run `python main.py` if NumPy and Matplotlib are already installed. For a fresh environment on Linux or macOS, run

```sh
git clone https://github.com/chuxiazhixiang/UAV-Motion-Planning.git
cd UAV-Motion-Planning
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The demo opens two Matplotlib windows. On a headless machine, `python main.py --no-show` writes both plots to `results/` as PDF and PNG. All calculations run on the CPU.

| 3D path | Position and waypoint times |
|:---:|:---:|
| ![Path through the cylinders](docs/path.png) | ![Position along each axis with markers at the waypoints](docs/trajectory.png) |

With 100 cylinders and seed 42, the path has 8 waypoints and a length of 23.5975 m. Flight time is 15.9943 s. Minimum clearance is 0.2101 m along the path and 0.2123 m along the trajectory.

![A narrow gap, a grid detour and a turn that cuts into the clearance band](docs/details.png)

The pale rings mark the 0.20 m clearance band. In the right panel, the dashed blue minimum-jerk curve passes through every waypoint but enters the band between two of them. The green curve clears the cylinder throughout the turn.

## Reproduce the figures and tables

```sh
python -m unittest -v
python experiments.py
python grid_study.py
python visualize.py
```

The full run includes the demo, a row of cylinders blocking the direct route, and 30 seeds at each of three obstacle densities. The grid study needs the full run. To check just the demo in a separate directory, use

```sh
python experiments.py --demo --output results/demo
python visualize.py --data results/demo --output results/demo/figures
```

| Output under `results/` | What to look for |
| --- | --- |
| `figures/` | PDF and PNG plots of the path, trajectory, close-ups, distributions, speed and jerk, and the cylinder barrier |
| `paths.csv`, `trajectories.csv` | Per-map metrics. Filter on `group=demo` for Tables 1 and 2. |
| `summary.csv` | Table 3 uses path rows by cylinder count. Table 4 uses trajectory rows with `cylinders=all`, including `valid` and the minimum of `gap_m`. |
| `grid_study.csv` | Cost and constraint checks for each path at three grid resolutions |
| `config.json`, `cases.csv` | Settings, seeds and rejected endpoints |
| `solutions.json` | Cylinder geometry, paths, segment durations and Bezier control points |
| `timings.csv` | Individual planning times in nanoseconds |

Each method runs once to warm up, then five times in rotating order. The reported planning time is the mean of the per-map medians. Map generation, independent checks, plotting and file I/O are outside the timer. Timings below are from a single CPU thread on a Xeon Gold 6430. The reference run used Python 3.10.12, NumPy 2.2.6 and Matplotlib 3.10.9.

## Batch results

The three sets use 50, 100 and 150 cylinders with seeds 0 through 29. In 27 of the 90 layouts, the start or goal already violates the clearance requirement. The comparisons use the remaining 63 layouts, with the demo and barrier recorded separately.

| Path method | Mean length (m) | Mean planning time (ms) |
| --- | ---: | ---: |
| Eight-connected grid A* | 24.508 | 14.17 |
| Grid A* with shortcuts | 23.941 | 14.36 |
| Full visibility graph | 23.623 | 223.95 |
| Ellipse search | 23.623 | 8.39 |

All four trajectory methods use the waypoints from the ellipse search. The means include all 63 trajectories per method, including the 19 minimum-jerk trajectories that violated clearance.

| Trajectory method | Passed | Mean flight time (s) | Mean integrated squared jerk (m²/s⁵) |
| --- | ---: | ---: | ---: |
| Stop at each waypoint | 63/63 | 20.94 | 102.18 |
| Minimum jerk without clearance constraints | 44/63 | 15.54 | 13.90 |
| Flight time only | 63/63 | 15.09 | 41.31 |
| Flight time and squared jerk | 63/63 | 15.26 | 31.74 |

The last method minimizes flight time plus 0.03 times integrated squared jerk. The mean cost for 5 x 8, 9 x 22 and 17 x 43 speed and duration grids was 18.4281, 16.2146 and 15.8872 s, respectively. The default 9 x 22 grid has at most 1,782 transitions per segment.

## Planning and checks

- [Environment](flight_environment.py) follows the [course simulator](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project/tree/df1f00bc4cf181ea460a6118b5ce0a768843267c) for cylinder sampling, map bounds and collision checks.
- [Path search](path_planner.py) samples the vertices of a 16-sided polygon around each inflated cylinder. A* searches the planar visibility graph, trying short detours first. Altitude varies linearly with horizontal arc length. The shortest-path guarantee applies to the sampled graph.
- [Trajectory planning](trajectory_planner.py) uses dynamic programming to choose waypoint speeds and segment durations. Quintic Bezier segments share velocity and acceleration at each waypoint. Subdivision bounds the derivatives and checks clearance between waypoints.
- [Validation](validation.py) checks whole line segments and evaluates the trajectory at endpoints and stationary points. It checks waypoint interpolation, continuity, rest at both ends, map bounds, clearance and the speed, acceleration and jerk limits of 2.5 m/s, 2 m/s² and 8 m/s³.
