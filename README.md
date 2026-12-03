# 智能移动机器人技术课程作业 2

对课程给定的 20 m × 20 m × 5 m 环境，先规划连接起点和终点的无碰撞折线，再生成连续追踪各航点的时间轨迹。默认使用随机种子 42、50 根满高圆柱障碍、起点 (1, 2, 0) m 和终点 (18, 18, 3) m。

## 运行

Python 3.10 或 3.11，CPU 即可。建议在本目录创建独立环境。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

默认打开两张图，分别显示三维路径和 x、y、z 随时间变化的轨迹及航点。无图形界面的环境可运行 `python main.py --no-show`，图片保存到 `results/`。

## 方法

- `path_planner.py` 使用圆柱外围候选点构建平面可见图。沿连续线段检测与圆柱面的净空，用起点至候选点再到终点的欧氏下界筛选椭圆内的顶点，A* 对照完整图保持最短路；高度沿平面弧长分配。[Informed RRT*](https://doi.org/10.1109/IROS.2014.6942976)
- `trajectory_generator.py` 用分段五次 Bézier 通过航点，联合选择共享航点速度的增益和各段时长。批量计算导数上界，并对选中曲线认证连续净空。位置导数限值为 2.5 m/s、2.0 m/s² 和 8.0 m/s³。[MINCO](https://doi.org/10.1109/TRO.2022.3160022) · [多航点速度优化](https://doi.org/10.1109/LRA.2024.3471388)
- `flight_environment.py` 按课程环境的随机采样、几何参数和接口独立实现。32 个随机种子的圆柱位置、半径和高度均与课程仓库逐项一致。[课程仓库对应版本](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project/tree/df1f00bc4cf181ea460a6118b5ce0a768843267c)

## 实验结果

种子 42 的路径长 23.553086 m，共 7 个航点。同一可见图上，椭圆 A* 用 8.71 ms，完整图 A* 用 67.47 ms，Dijkstra 用 584.23 ms。

| 轨迹方法 | 计划飞行时间/s | 轨迹生成 CPU/ms | 连续净空下界/m | 加加速度 RMS/(m/s³) |
| --- | ---: | ---: | ---: | ---: |
| 统一缩放 | 30.218 | 1.83 | 0.205927 | 0.609 |
| 速度时长联合分配 | 15.707 | 4.05 | 0.201572 | 1.441 |

从给定地图和端点直接计时到轨迹输出，全图 A* 配统一缩放用 **69.37 ms**，椭圆 A* 配联合分配用 **13.38 ms**。上述计算耗时为预热后 7 次单线程 CPU 运行的中位数。

![课程场景的三维路径](docs/path.png)

![五次轨迹的三轴时间曲线和航点](docs/trajectory.png)
