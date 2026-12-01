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

- `path_planner.py` 使用圆柱外围候选点构建平面可见图。沿连续线段检测与圆柱面的净空，以 A* 搜索图中最短路；高度按平面弧长分配。
- `trajectory_generator.py` 用分段五次 Bézier 曲线插值各航点，利用控制点界验证连续清障并约束速度、加速度和 jerk（加加速度）。
- `flight_environment.py` 按课程环境的随机采样、几何参数和接口独立实现。32 个随机种子的圆柱位置、半径和高度均与课程仓库逐项一致。[课程仓库对应版本](https://github.com/sli-zju/Intelligent_Mobile_Robotics_Project/tree/df1f00bc4cf181ea460a6118b5ce0a768843267c)

## 实验结果

| 种子 42 的指标 | 实测值 |
| --- | ---: |
| 折线长度及航点数 | 23.553086 m，7 个 |
| 折线最小净空 | 0.220000 m |
| A* 搜索一条路径 | 68.8 ms |
| 同图 Dijkstra 搜索 | 522.3 ms |
| 连续穿越时长 | 30.218 s |
| 同约束下逐点停走时长 | 42.249 s |
| 穿越轨迹的连续净空下界 | 0.205927 m |

路径计时包含候选点、图搜索与净空计算，在 Xeon Gold 6430 上预热后重复 7 次，取中位数。轨迹时长来自位置曲线的时间参数，两种方案使用相同的速度、加速度与加加速度上限。

![课程场景的三维路径](docs/path.png)

![五次轨迹的三轴时间曲线和航点](docs/trajectory.png)
