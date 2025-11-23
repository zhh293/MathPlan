## 使用说明（含运行步骤与展示建议）

### 1. 环境准备
- 建议 Python ≥ 3.10。
- 安装依赖：
  ```
  python -m venv .venv
  .venv\Scripts\activate  # macOS/Linux 使用 source .venv/bin/activate
  pip install numpy scipy matplotlib
  ```
  `matplotlib` 仅在需要可视化时安装，脚本会自动判断是否可用。
- 项目结构：
  ```
  docs/
    solution_overview.md   # 建模思路与亮点及公式推导
    usage_guide.md         # 本说明
  src/
    robot_motion.py        # 全部算法、CUL 汇总、可视化示例
  ```

### 2. 快速演示
- 运行全部示例：
  ```
  python src/robot_motion.py --demo all
  ```
  输出将包含：
  - **问题 1**：末端位形、Lyapunov 值、ZMP 裕度、力矩安全裕度以及 CUL 约束报告；
  - **问题 2**：最优时间、速度峰值、障碍物安全裕度、Pontryagin 切换时刻；
  - **问题 3**：四关节相位序列、协同平衡所需力矩；
  - **问题 4**：能耗分解、总能量、电池余量及效率/电压退化灵敏度。

- 单独调试某个子问题，将 `--demo` 换成 `q1`/`q2`/`q3`/`q4`。

### 3. 如何与论文对应
| 论文章节 | 代码/图示 | 说明 |
| --- | --- | --- |
| 动作与姿态解算 | `HumanoidArmKinematics` | 使用 POE + Lyapunov 的安全验证，可直接截图 Jacobian 与安全裕度表 |
| 轨迹优化 | `TrajectoryPlanner.optimal_time_scaling` + `pontryagin_switch` | 展示 jerk 连续 S 曲线、时间缩放结果与切换时刻 |
| 多关节协同 | `MultiJointCoordinator.simulate` | 输出四关节相位/幅值，可用于图 6 的拓展论证 |
| 能耗优化 | `EnergyOptimizer.reallocate` | 生成能耗占比饼图、能量余量条形图 |

### 4. 可视化建议
- 若已安装 Matplotlib，可在 `run_demo` 后调用：
  ```python
  from src.robot_motion import Visualizer, StagePath, TrajectoryPlanner
  stage = StagePath()
  planner = TrajectoryPlanner(stage)
  profile = planner.optimal_time_scaling()
  Visualizer().plot_trajectory(profile)
  ```
- 使用 `sim["time"]` 与 `sim["angles"]` 绘制相位轨迹或李萨如图突出同步/反同步。
- `energy_report["breakdown"]` 用于 Sankey/堆叠柱状图；`sensitivity` 结果可画蜘蛛图展示鲁棒性。

### 5. 进一步扩展
- **CUL 自定义**：修改 `run_demo` 中 `CULAssembler` 的目标/约束，即可模拟不同任务权重，便于做多方案对比。
- **真实控制接口**：把 `TrajectoryPlanner` 输出的 `path` 及时间戳发送给下位机，同时以 `pontryagin_switch` 结果对关键关节做前馈补偿。
- **参数替换**：在 `ArmParameters` 中填写实测尺寸或导入 CAD 生成的惯量矩阵；`EnergyParams` 可填入真实电池衰减数据。
- **批量实验**：可在脚本里编写循环，随机扰动手臂长度、质量、障碍位置，统计安全裕度分布以支持鲁棒性论证。

> 搭配 `docs/solution_overview.md` 使用即可形成“思路 + 算法 + Demo”一体化展示，在评审问答中重点强调层次建模与多目标协同的优势。

