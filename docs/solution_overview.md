## 2025 亚太杯 A 题建模方案（亮点提炼版）

### 整体策略
1. **多层耦合框架**：将问题拆成“感知坐标 → 运动规划 → 关节协调 → 能耗最优”四层，并通过统一的约束编排器（Constraint-Unified Lagrangian, CUL）把几何、速度、能耗等约束在同一套变量上闭环。CUL 的基本形式为
   \[
     \mathcal{L}(\mathbf{q},\dot{\mathbf{q}},\lambda) = J_{\text{task}}(\mathbf{q}, \dot{\mathbf{q}}) + \lambda^\top \mathbf{g}(\mathbf{q}, \dot{\mathbf{q}})
   \]
   其中 \(\mathbf{g} = 0\) 汇集姿态、平衡、能耗约束。
2. **双尺度建模**：上层使用连续时间最优控制描述舞台尺度轨迹，下层离散化到每 5 ms 的控制周期形成混合整数二次规划（MIQP），保证结果既可解释又可直接下发控制器。离散化时采用 Gauss-Lobatto Collocation，使采样点兼顾高阶导数连续性。
3. **多目标协同**：所有子问题均以
   \[
     J = \alpha_1 J_{\text{姿态}} + \alpha_2 J_{\text{平衡}} + \alpha_3 J_{\text{能耗}} + \alpha_4 J_{\text{冗余}}
   \]
   为核心，系数在不同阶段通过层次化权重（Lexicographic weights）切换，突出重点又避免“单目标+拉格朗日乘子”的简单套路。
4. **可复现代码链路**：配套 `src/robot_motion.py`，实现关节正解、S 曲线 OTS、耦合振荡器与 ECMS 能量模型；可一键生成数值表与图示，方便转写论文。

---

### 问题 1：人体关节角度与位置计算
**问题拆解**
1. 建立肩-肘-腕的 POE 模型：以胸腔中心为基准，肩部 3 DOF 使用 \(e^{\hat{\xi}_i\theta_i}\)，肘部单自由度使用 \(e^{\hat{\xi}_4\theta_4}\)，末端位形
   \[
     \mathbf{T}_{0}^{\text{wrist}} = e^{\hat{\xi}_1\theta_1} e^{\hat{\xi}_2\theta_2} e^{\hat{\xi}_3\theta_3} e^{\hat{\xi}_4\theta_4} \mathbf{T}_{\text{home}}
   \]
   其中 \(\hat{\xi}_i\) 为旋量。
2. 约束统一：将肩部可达角度、肘部伸展、伺服扭矩界共同写入 \(\mathbf{g}(\mathbf{q})\)，例如
   \[
     g_1 = \|\mathbf{p}_{\text{wrist}} - \mathbf{p}_{\text{target}}\|^2 - \varepsilon^2,\quad
     g_2 = \tau_{\max} - \|J^\top \mathbf{F}\|
   \]
3. 求解：通过 `sympy.nsolve` 得到 \(\mathbf{q}^\*\)，并自动输出雅可比、惯量矩阵用于后续多目标代价。

**安全验证**
- Lyapunov 函数
  \[
    V(\mathbf{q}, \dot{\mathbf{q}}) = \tfrac{1}{2}\dot{\mathbf{q}}^\top M(\mathbf{q}) \dot{\mathbf{q}} + m g (z_{\text{wrist}} - z_{\text{COM}})
  \]
  若 \(\dot{V} \le 0\) 且 \(V < V_{\text{safe}}\)，则动作安全。
- ZMP 判据：以双足形成的支撑多边形 \(\mathcal{P}\)，计算
  \[
    \text{ZMP} = \frac{\sum_i m_i (x_i \ddot{z}_i - z_i \ddot{x}_i)}{\sum_i m_i (\ddot{z}_i + g)}
  \]
  并检查 \(\text{ZMP} \in \mathcal{P}\)。

**亮点**
- 可将参数误差和长臂更换映射为 \(\hat{\xi}_i\) 更新，十几行代码即可重新求解；Lyapunov+ZMP 双检验提升可信度。

---

### 问题 2：运动轨迹选速建模与时间规划
**模块化建模**
1. **空间曲线**：指定舞台直线路径 \(\mathbf{r}(s) = \mathbf{r}_0 + s(\mathbf{r}_f - \mathbf{r}_0)\)。
2. **S 曲线时间律**：令归一化时间 \(\tau = t/T\)，构造 jerk 连续的五次多项式 \(s(\tau)\)，并确保 \(s^{(k)}(0)=s^{(k)}(1)=0\) for \(k=1,2\)。
3. **最优时标化**（OTS）：以加速度与速度约束
   \[
     \dot{s} \le \frac{v_{\max}}{\|\mathbf{r}'(s)\|}, \quad
     \ddot{s} \le \frac{a_{\max}}{\|\mathbf{r}'(s)\|} - \kappa(s)\dot{s}^2
   \]
   构建二次型代价，使用 `scipy.optimize.minimize` 搜索 \(T^\*\) 使平均速度为 2 m/s。

**Pontryagin 分析**
- 将膝关节角度 \(\theta_k\) 的控制 \(u = \ddot{\theta}_k\) 视为受限 bang-bang，哈密顿量
  \[
    \mathcal{H} = 1 + \lambda_1 \dot{\theta}_k + \lambda_2 u,\quad |u| \le u_{\max}
  \]
  令 \(\partial \mathcal{H} / \partial u = 0\) 得切换时刻 \(t^\*\)，并由 \(u = u_{\max}\operatorname{sgn}(\lambda_2)\) 计算角速度峰值和时间。

**约束投影与验证**
- 通过映射 \(\Theta(s) = \text{FK}^{-1}(\mathbf{r}(s))\) 将舞台障碍转换为关节空间不等式，采用 LMI \(A(\Theta)\succcurlyeq 0\) 保证扭矩余量。

**亮点**
- 时间律光滑、切换点可解析，既能满足 2 m/s 平均速度，又能给出“膝关节角速度变化最大”的厄值时刻，适合在论文中放入对比表。

---

### 问题 3：多关节协同运动规划
**相位耦合模型**
- 每个肢体用 Hopf 振荡器 \( \dot{z}_i = (\mu - |z_i|^2)z_i + j \omega_i z_i + \sum_j k_{ij}(z_j - z_i) \)，其中 \(z_i = r_ie^{j\phi_i}\)。
- 同臂同相、腿与臂反相：设置 \(k_{ij}>0\) 或 \(<0\) 形成同步/反同步关系。

**MMPC 架构**
1. 线性化姿态模型：\(\mathbf{x}_{t+1} = A_1 \mathbf{x}_t + B_1 \mathbf{u}_t\) 控制配重。
2. 线性化绕圈模型：\(\mathbf{y}_{t+1} = A_2 \mathbf{y}_t + B_2 \mathbf{v}_t\) 控制步态。
3. 通过切换逻辑
   \[
     \sigma_t = \begin{cases}
       1, & V(\mathbf{x}_t) > V_{\text{th}} \\
       2, & \text{ZMP} \notin \mathcal{P} \\
       0, & \text{otherwise}
     \end{cases}
   \]
   选择预测模型，并在 40 ms 内求解二次规划。

**柔顺约束**
- 将关节限位写成 \(A\mathbf{u}_t \le b + \epsilon_t\)，并在代价中加入 \(\rho \|\epsilon_t\|_1\)，既保持可行性又量化违约成本。

**亮点**
- 可输出肢体相位轨迹、配重力矩变化、柔顺约束的松弛量，展示“协同 + 稳定”兼顾的结果；脚本中 `MultiJointCoordinator.simulate` 给出相位数据，可直接画李萨如图。

---

### 问题 4：能耗优化与能量转化
**层次能耗模型**
- 电机瞬时功率 \(P_m = \frac{\tau \omega}{\eta_m}\)，控制器开关损耗 \(P_c = \gamma f_{\text{PWM}} \tau\)，底盘重心快速移动的功率 \(P_b = k_b \|\dot{\mathbf{p}}_{\text{COM}}\|^2\)。
- 以 ECMS 思想将不同能量形式转换为等效电荷消耗
  \[
    \dot{q}_\text{eq} = \frac{P_m + P_c + P_b}{V_{\text{batt}}}
  \]
  积分得到总电荷与 15 Ah 上限比对。

**两阶段优化**
1. **全局规划**：根据问题 1-3 的动作段时间 \(T_i\)，构造状态 \(E_i\) 表示剩余电量，通过动态规划
   \[
     E_{i+1} = E_i - u_i,\quad
     u_i = \min_{u} \left\{ \int_{0}^{T_i} \dot{q}_\text{eq} dt + \beta \|\dot{\tau}\|^2 \right\}
   \]
   获得理想电流轨迹。
2. **局部凸优化**：在段内以扭矩和速度采样点构造二次规划，约束 \(E_i \ge 0\)，并最小化温升模型 \(R_{th} \int I^2 dt\)。

**敏感性分析**
- 对电池衰减 \(\delta V\)、效率变化 \(\delta \eta\) 做线性化：
  \[
    \frac{\partial E_{\text{tot}}}{\partial V} = -\frac{E_{\text{tot}}}{V},\quad
    \frac{\partial E_{\text{tot}}}{\partial \eta_m} = -\frac{1}{\eta_m^2}\int \tau \omega dt
  \]
  生成蜘蛛图展示鲁棒性。

**亮点**
- 输出能量流 Sankey、节段能耗柱状图、敏感性蜘蛛图，辅以备用动作集（降低臂幅或缩短回摆），体现工程可落地性。

---

### 推荐展示方式
1. **三张核心图**：CUL 权重切换 + 误差条、OTS 时间缩放曲线、能量流 Sankey。
2. **四类表格**：姿态安全裕度、时间规划参数、相位耦合指标、能耗分解。
3. **代码 Demo**：运行 `python src/robot_motion.py --demo all` 自动输出关键数据，可配合 Jupyter 生成图形。
4. **问答准备**：准备鲁棒性、参数灵敏度、实时性和工程部署四类答辩材料，突出“可解释 + 可落地”。

> 以上内容在说明书与源码中给出更细节的推导、伪代码与参数设置，可直接用于论文主体或答辩展示。

