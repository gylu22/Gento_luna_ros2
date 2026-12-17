# Gento Luna 加速度级 QP-WBC 控制层设计方案

本文档为 `gento_luna_ros2` 规划并设计**固定基座 22-DOF 加速度级逆动力学 QP-WBC（Whole-Body Control）** 控制层，用于在驻车作业与 MIT 力位混合接口下，替代当前的开环插值 + 事后力矩硬截断方案，提升轨迹顺滑度、抑制浮动底盘晃动并实现力矩与质心（CoM）硬约束保障。

---

## 1. 背景与系统前提

1. **作业模式与动力学建模前提**：
   - 真机运行中底盘轮子移动与躯干/手臂操作不同时发生（驻车作业），因此 WBC 内部动力学模型可按**固定基座（Fixed-Base）**建立（复用 `pt210` 环境已安装的 `Pinocchio 4.0`）。
   - 仿真端 MuJoCo 保持**浮动基座（Floating-Base）**运行，作为物理真实性校验与实时倾覆监控（`base/tipping_detected`）。
2. **底层驱动接口（A 类：MIT 力位混合接口）**：
   - 底层关节控制律为 $\tau = k_p (q_{\text{cmd}} - q) + k_d (\dot{q}_{\text{cmd}} - \dot{q}) + \tau_{\text{ff}}$。
   - 当前实现为 `PD + Pinocchio 非线性项 C(q, qd)qd + g(q) + 事后硬截断`，缺少惯性项 $M(q)\ddot{q}$ 前馈，且单轴事后截断会破坏多关节协同方向、加剧晃动。
3. **上游规划输入**：
   - `gento_luna_curobo` 输出的 `FollowJointTrajectory` 已包含 22 个受控关节的参考位置 $q_{\text{ref}}$、参考速度 $\dot{q}_{\text{ref}}$ 与参考加速度 $\ddot{q}_{\text{ref}}$，可直接作为 WBC 加速度级 QP 的跟踪参考。

---

## 2. 架构与命名评审

- **分层目录**：`src/control/`
- **功能包名**：`gento_luna_wbc`（构建类型：`ament_python`；核心矩阵与 Pinocchio API 与 C++ 一致，后续若真机需要 500–1000 Hz 闭环可平滑迁移 C++）。
- **模块边界与 A/B 对比设计**：
  - 保留 `src/control/gento_luna_trajectory_executor` 作为轻量开环插值基线，不被 Pinocchio / QP 依赖污染；
  - `gento_luna_wbc` 对外暴露完全一致的 `follow_joint_trajectory` Action 接口，在 `mujoco_simulation_bringup.launch.py` 中通过 `use_wbc:=true/false` 一键切换，**规划层与抓取协调层零改动**。

```mermaid
flowchart LR
    Planner["curobo_planner_node (q_ref, dq_ref, ddq_ref)"] --> Coord["grasp / dual_arm coordinator_node"]
    Coord -->|"FollowJointTrajectory"| WBC["wbc_controller_node (100 Hz 22-DOF QP-WBC)"]
    Sim["mujoco_sim_node (浮动基座物理仿真)"] -->|"joint_states (q, dq)"| WBC
    Sim -->|"base/tipping_detected"| WBC
    WBC -->|"joint_commands (q_cmd, dq_cmd, tau_ff)"| Sim
```

---

## 3. 22-DOF 加速度级 QP-WBC 数学模型

### 3.1 决策变量
$$x = \ddot{q} \in \mathbb{R}^{22}$$
对应 `controlled_joints.yaml` 中的 22 个受控关节（6-DOF 腿/躯干 + 双 7-DOF 臂 + 2-DOF 头部，不含轮子与夹爪）。如需保证 CoM 约束始终可行，可附加 2 维松弛变量 $s \in \mathbb{R}^{2}_{\ge 0}$。

### 3.2 目标函数（分层加权二次规划）
$$\min_{\ddot{q}} \; \frac{1}{2}\ddot{q}^T H \ddot{q} + g^T \ddot{q}$$

由以下加权任务项累加构成：

1. **关节轨迹跟踪（主任务，直接吸收 CuRobo $\ddot{q}_{\text{ref}}$）**：
   $$\ddot{q}_{\text{des}} = \ddot{q}_{\text{ref}} + K_p (q_{\text{ref}} - q) + K_d (\dot{q}_{\text{ref}} - \dot{q})$$
   $$J_{\text{track}} = w_{\text{track}} \, \|\ddot{q} - \ddot{q}_{\text{des}}\|_{W_{\text{joint}}}^2$$
2. **（可选）末端任务空间局部跟踪**：
   利用 Pinocchio 雅可比 $J_{\text{ee}}(q)$ 与 $\dot{J}_{\text{ee}}\dot{q}$：
   $$J_{\text{ee\_task}} = w_{\text{ee}} \, \|J_{\text{ee}}\ddot{q} + \dot{J}_{\text{ee}}\dot{q} - \ddot{x}_{\text{des}}\|^2$$
3. **Jerk 平滑正则（消除启停顿挫与高频抖动）**：
   $$J_{\text{jerk}} = w_{\text{jerk}} \, \|\ddot{q} - \ddot{q}_{\text{prev}}\|^2$$
4. **躯干/头部抑晃正则（减小对浮动底盘的反作用冲击）**：
   $$J_{\text{reg}} = w_{\text{body}} \, \|\ddot{q}_{\text{Leg}}\|^2 + w_{\text{head}} \, \|\ddot{q}_{\text{Head}}\|^2$$

### 3.3 线性不等式硬约束（每拍在当前状态 $(q, \dot{q})$ 下线性化）

1. **力矩安全限幅约束（取代事后硬截断）**：
   由 Pinocchio 计算质量矩阵 $M(q)$ 与非线性项 $h(q,\dot{q}) = C(q,\dot{q})\dot{q} + g(q)$，预留底层 PD 余量 $\tau_{\text{margin}}$：
   $$\tau_{\min} + \tau_{\text{margin}} \le M(q)\ddot{q} + h(q,\dot{q}) \le \tau_{\max} - \tau_{\text{margin}}$$
2. **二阶关节位置 / 速度 / 加速度安全边界**：
   结合控制周期 $\Delta t$ 与前瞻制动步长 $\Delta t_{\text{pos}}$ 合并为盒约束 $\ddot{q}_{\text{lb}} \le \ddot{q} \le \ddot{q}_{\text{ub}}$：
   $$\ddot{q}_{\text{lb}} = \max\!\left(\ddot{q}_{\min},\; \frac{\dot{q}_{\min}-\dot{q}}{\Delta t},\; \frac{2(q_{\min} - q - \dot{q}\Delta t_{\text{pos}})}{\Delta t_{\text{pos}}^2}\right)$$
   $$\ddot{q}_{\text{ub}} = \min\!\left(\ddot{q}_{\max},\; \frac{\dot{q}_{\max}-\dot{q}}{\Delta t},\; \frac{2(q_{\max} - q - \dot{q}\Delta t_{\text{pos}})}{\Delta t_{\text{pos}}^2}\right)$$
3. **实时 2D CoM 支撑矩形约束（带大惩罚松弛）**：
   利用含 `base_Link` 质量的整机 CoM 位置 $c_{xy}$、速度 $\dot{c}_{xy}$、雅可比 $J_{\text{CoM},xy}$ 与漂移加速度 $\dot{J}_{\text{CoM},xy}\dot{q}$：
   $$c_{\min} - s \le c_{xy} + \dot{c}_{xy}\Delta t_{\text{com}} + \frac{1}{2}\big(J_{\text{CoM},xy}\ddot{q} + \dot{J}_{\text{CoM},xy}\dot{q}\big)\Delta t_{\text{com}}^2 \le c_{\max} + s$$

### 3.4 MIT 力位混合指令生成与防风卷积分

QP 求解出最优加速度 $\ddot{q}^*$ 后，生成 A 类接口下发量：

- **前馈力矩**（填入 `JointState.effort`）：
  $$\tau_{\text{ff}} = M(q)\ddot{q}^* + h(q,\dot{q})$$
- **二阶指令积分**（维护内部参考状态，避免从实测值硬重置导致软绵滞后）：
  $$\dot{q}_{\text{cmd}} = \dot{q}_{\text{prev}} + \ddot{q}^*\Delta t, \qquad q_{\text{cmd}} = q_{\text{prev}} + \dot{q}_{\text{prev}}\Delta t + \frac{1}{2}\ddot{q}^*\Delta t^2$$
- **防风卷钳位**（防碰撞或卡滞时积分无限累积）：
  $$q_{\text{cmd}} \leftarrow \text{clip}\big(q_{\text{cmd}},\; q_{\text{meas}} - e_{\max},\; q_{\text{meas}} + e_{\max}\big)$$

---

## 4. 标准目录树与模块职责

纯算法核与 ROS 2 通信壳严格解耦，所有算法模块独立于 `rclpy`，便于纯 Python 单元测试：

```text
src/control/gento_luna_wbc/
├── package.xml                          # 包元数据与依赖声明
├── setup.py / setup.cfg                 # ament_python 安装入口及 config/launch 安装
├── resource/gento_luna_wbc              # ament 索引标记
├── config/
│   └── wbc_params.yaml                  # 频率、QP 权重、力矩余量、CoM 边界、防风卷阈值
├── launch/
│   └── wbc_controller.launch.py         # 启动 wbc_controller_node（支持 namespace/remappings/use_sim_time）
├── gento_luna_wbc/
│   ├── __init__.py
│   ├── pinocchio_model.py               # 固定基座 Pinocchio 封装（22 轴映射、M/h、含 base_Link 整机 CoM 与雅可比）
│   ├── tasks.py                         # Task 抽象：关节跟踪、末端跟踪、Jerk 平滑、躯干抑晃
│   ├── constraints.py                   # Constraint 抽象：力矩限幅、二阶关节限位、2D CoM 支撑矩形
│   ├── qp_wbc.py                        # 标准 QP 组装与 OSQP warm-start 求解
│   ├── integrator.py                    # 带相对实测值钳位的防风卷二阶积分器
│   └── wbc_controller_node.py           # ROS 2 Node：FollowJointTrajectory ActionServer + 100 Hz 闭环控制
├── test/
│   ├── test_pinocchio_model.py          # 校验 M/h 与整机 CoM（含 base_Link）一致性
│   ├── test_qp_wbc.py                   # 校验力矩硬约束、Jerk 平滑、CoM 约束与松弛可行性
│   └── test_integrator.py               # 校验防风卷钳位与状态复位
└── README.md                            # 包功能、依赖、启动方式、接口与调参说明
```

---

## 5. 节点与通信接口设计表

全程复用 ROS 2 标准消息与现有接口，无需新增自定义 `.msg/.action`：

| 类别 | 名称 | 类型 | QoS / 默认值说明 |
| :--- | :--- | :--- | :--- |
| **节点名** | `wbc_controller_node` | 可执行文件：`wbc_controller_node` | 支持外部 `namespace` 与 Launch 重映射 |
| **Action Server** | `follow_joint_trajectory` | `control_msgs/action/FollowJointTrajectory` | 与 `trajectory_executor_node` 同构 |
| **订阅 Topic** | `joint_states` | `sensor_msgs/msg/JointState` | `Reliable, Volatile, depth=10`；输入实测 $(q, \dot{q})$ |
| **订阅 Topic** | `base/tipping_detected` | `std_msgs/msg/Bool` | `Reliable, Transient Local, depth=1`；失稳时立即中止轨迹 |
| **发布 Topic** | `joint_commands` | `sensor_msgs/msg/JointState` | `Reliable, Volatile, depth=1`；含 `position`、`velocity`、`effort` ($\tau_{\text{ff}}$) |
| **关键参数** | `control_rate_hz` | `double` | 默认 `100.0`（$\Delta t = 0.01\text{ s}$） |
| **关键参数** | `track_kp` / `track_kd` | `double` | 默认 `60.0` / `16.0` |
| **关键参数** | `weight_track` / `weight_jerk` / `weight_body` / `weight_head` | `double` | 默认 `100.0` / `2.0` / `15.0` / `20.0` |
| **关键参数** | `torque_margin_ratio` | `double` | 默认 `0.15`（为底层 MIT PD 预留力矩余量） |
| **关键参数** | `integrator_max_pos_error_rad` | `double` | 默认 `0.05`（防风卷钳位阈值） |
| **关键参数** | `enable_com_constraint` / `com_support_bounds_m` | `bool` / `double[4]` | 默认 `true` / `[-0.23, 0.23, -0.205, 0.205]` |
| **关键参数** | `publish_feedforward_effort` | `bool` | 默认 `true`（`true` 适配 A 类 MIT 接口，`false` 退化为纯位置/速度伺服） |

---

## 6. 创建命令与已有包最小适配步骤

### 6.1 在 `pt210` 环境安装 QP 求解器（以 OSQP 为例）
```bash
conda activate pt210
conda install -c conda-forge osqp
# 如需使用 pip 或其他求解器（如 proxsuite），可按环境二选一：
# pip install osqp
```

### 6.2 创建 `gento_luna_wbc` 功能包
```bash
mkdir -p /home/kk/code/ros2/gento_luna_ros2/src/control
cd /home/kk/code/ros2/gento_luna_ros2/src/control

ros2 pkg create gento_luna_wbc \
  --build-type ament_python \
  --dependencies rclpy control_msgs sensor_msgs std_msgs trajectory_msgs ament_index_python gento_luna_description gento_luna_trajectory_executor
```

### 6.3 已有包的最小适配
1. **`gento_luna_mujoco_sim`**（`sim_node.py`）：
   - 在 `_command_callback()` 中检查 `message.effort`：当 `effort` 非空且长度与 `name` 一致时，直接将其写入执行器前馈偏置，并**跳过内部 `PinocchioDynamics.nonlinear_effects` 计算**；当 `effort` 为空时，保持原内部补偿逻辑不变，完全兼容 `trajectory_executor_node`。
2. **`gento_luna_bringup`**（`mujoco_simulation_bringup.launch.py`）：
   - 新增 Launch 参数 `use_wbc`（默认 `false`）：`false` 启动原 `trajectory_executor_node`，`true` 启动 `wbc_controller_node`（互斥启动，共享同一套话题与 Action 重映射）。

---

## 7. 关键工程避坑提示

1. **杜绝前馈力矩双重补偿**：`wbc_controller_node` 已通过 `joint_commands.effort` 下发完整 $\tau_{\text{ff}} = M(q)\ddot{q}^* + C(q,\dot{q})\dot{q} + g(q)$，`mujoco_sim_node` 收到非空 `effort` 时必须自动关闭自身的 `nonLinearEffects` 叠加，否则会出现双倍重力补偿导致发散。
2. **Pinocchio 整机 CoM 与雅可比必须并入 `base_Link`（`inertias[0]`）**：
   - 固定基座 URDF 下，`pin.centerOfMass` 与 `pin.jacobianCenterOfMass` 默认只统计可动连杆质量 $m_{\text{movable}}$，遗漏根连杆 `base_Link` 的 $69.1\text{ kg}$ 底盘质量。
   - 必须按总质量 $m_{\text{total}} = m_{\text{base}} + m_{\text{movable}}$ 修正整机 CoM 位置与雅可比：
     $$c_{\text{total}} = \frac{m_{\text{base}} c_{\text{base}} + m_{\text{movable}} c_{\text{movable}}}{m_{\text{total}}}, \qquad J_{\text{CoM, total}} = \frac{m_{\text{movable}}}{m_{\text{total}}} J_{\text{CoM, movable}}$$
3. **参考轨迹插值连续性与安装配置**：
   - 对 CuRobo 轨迹采样 $(q_{\text{ref}}, \dot{q}_{\text{ref}}, \ddot{q}_{\text{ref}})$ 时使用三次 Hermite / 样条连续插值，避免分段线性差分导致 $\ddot{q}_{\text{ref}}$ 阶跃跳变；
   - 在 `setup.py` 的 `data_files` 中正确声明 `config/*.yaml` 与 `launch/*.launch.py`，确保 `colcon build --symlink-install` 后 Launch 可定位参数文件。

---

## 8. 实测问题复盘与当前妥协实现（忠实跟踪型 500 Hz ID-WQP）

### 8.1 原始“改轨 + 二次积分”加速度级 QP 方案的实测问题

按第 3 节原始方案（外环虚拟 PD + 躯干抑晃权重 + 实时 CoM 推力 + 二次积分生成 $q_{\text{cmd}}$）接入 MuJoCo 顺序抓取实测后，暴露出以下可复现问题：

1. **改轨破坏规划避障**：CuRobo 仅给箱壁预留约 `2.5 cm` 碰撞激活间隙；WBC 在不感知障碍物的情况下，因 `weight_body` 打折跟踪、外环滞后切弯或 CoM 边界反向拉拽，使末端偏离无碰撞路径，导致第二个方块擦碰箱沿掉落。
2. **串联双环与跨话题延迟引发顿挫**：ROS 2 跨节点状态反馈（原 50 Hz）叠加外环高增益虚拟 PD 与二次积分，在底层 500 Hz PD 之前形成串联双环滞后与过冲；且早期每拍重建 `osqp.OSQP().setup()` 叠加固定 `time.sleep(period)` 引发周期拍频抖动。
3. **离散参考加速度毛刺**：CuRobo 40 Hz 航点加速度直接乘以 $M(q)$ 注入前馈力矩，放大了高频力矩毛刺。

### 8.2 当前妥协实现思路（忠实轨迹跟踪型 500 Hz WQP）

为在**严格保避障**的前提下保留动力学前馈与力矩硬护栏，当前落地版本（[qp_wbc.py](../src/control/gento_luna_wbc/gento_luna_wbc/qp_wbc.py) & [wbc_params.yaml](../src/control/gento_luna_wbc/config/wbc_params.yaml)）采用了**忠实跟踪型单级加权逆动力学 QP（Weighted QP, WQP）**：

- **几何路径不改写**：开启 `use_direct_reference_command: true`，直接下发 CuRobo 插值得到的 $(q_{\text{ref}}, \dot{q}_{\text{ref}})$ 给底层 MIT PD，彻底消除串联双环切弯与擦箱壁风险。
- **QP 专注求解安全平滑前馈力矩**：QP 仅以 $\ddot{q} \in \mathbb{R}^{22}$ 跟踪低通滤波后的参考加速度 $\ddot{q}_{\text{ref,filt}}$（`acc_filter_alpha: 0.25`），在力矩与二阶关节硬约束下输出 $\tau_{\text{ff}} = M(q)\ddot{q}^* + h(q,\dot{q})$。
- **500 Hz 实时性优化**：
  - 仿真 `joint_states` 提升至 **100 Hz**（对齐真机常见反馈频率）；
  - WBC 以 **500 Hz** 绝对单调时钟节拍运行（Action feedback 降频至 100 Hz）；
  - 预构固定 CSC 稀疏模板，首拍 `osqp.setup()` 后每拍原地调用 `solver.update(q, Ax, l, u)` + warm-start，实测 `Pinocchio + OSQP` 单步耗时 **`mean = 0.196 ms / p95 = 0.207 ms / max = 0.272 ms`**（远低于 2.0 ms 周期预算）。

### 8.3 当前 WQP 的类型、目标函数与优先级

- **QP 类型**：**单级加权型（Weighted-Sum）、严格凸（Strictly Convex）固定基座加速度级逆动力学 QP**，标准形式 $\min_x \frac{1}{2}x^T P x + q^T x$（$P$ 为正定对角阵），决策变量默认 22 维 $x = \ddot{q} \in \mathbb{R}^{22}$（开启 CoM 约束时为 24 维 $[\ddot{q}, s_{\text{com}}]$）。
- **目标函数与软优先级分层**（硬约束高于一切目标项）：

| 优先级 | 任务项 | 数学形式 | 当前默认参数与状态 |
| :---: | :--- | :--- | :--- |
| **1（可选最高）** | CoM 松弛惩罚 | $w_{\text{slack}}\|s_{\text{com}}\|^2$ | `20000.0`（当前 `enable_com_constraint: false` 关闭） |
| **2（主任务）** | 参考加速度跟踪 | $w_{\text{track}}\|\ddot{q} - \ddot{q}_{\text{des}}\|^2$<br>$\ddot{q}_{\text{des}} = \ddot{q}_{\text{ref,filt}} + K_p e_q + K_d e_v$ | **`weight_track = 1000.0`**，当前纯跟踪模式下 `track_kp = 0.0`、`track_kd = 0.0` |
| **3（次任务）** | Jerk 平滑正则 | $w_{\text{jerk}}\|\ddot{q} - \ddot{q}_{\text{prev}}\|^2$ | **`weight_jerk = 0.5`**（抑制相邻 2 ms 节拍加速度与力矩毛刺） |
| **4（可选正则）** | 躯干 / 头部抑晃 | $w_{\text{body}}\|\ddot{q}_{\text{Leg}}\|^2 + w_{\text{head}}\|\ddot{q}_{\text{Head}}\|^2$ | `0.0` / `0.0`（当前关闭，避免躯干跟踪打折切弯） |

### 8.4 当前 WQP 的约束条件（硬约束）

全部以 OSQP 双边不等式 $l \le Ax \le u$ 表达：

1. **关节力矩安全硬约束（22 行，核心物理约束）**：
   $$-0.85\,\tau_{\max} \le M(q)\ddot{q} + h(q,\dot{q}) \le +0.85\,\tau_{\max}$$
   - `torque_margin_ratio = 0.15` 预留 15% 峰值余量给底层高频 MIT PD（与主流 MIT 真机不把底层高频 $\tau_{\text{pd}}$ 硬塞进 QP 的做法一致）；若极端外扰下 $h$ 本身超过 $0.85\tau_{\max}$，自动放宽至 $1.0\tau_{\max}$ 保证 QP 始终可行。
2. **二阶关节位置 / 速度 / 加速度盒约束（22 行）**：
   $$\ddot{q}_{\text{lb}} \le \ddot{q} \le \ddot{q}_{\text{ub}}$$
   每拍对 $|\ddot{q}| \le 12.0\text{ rad/s}^2$、一步速度边界 $\dot{q} + \ddot{q}\Delta t \in [-v_{\max}, v_{\max}]$ 与前瞻位置制动边界 $q + \dot{q}\Delta t_{\text{pos}} + \frac{1}{2}\ddot{q}\Delta t_{\text{pos}}^2 \in [q_{\min}, q_{\max}]$（$\Delta t_{\text{pos}} = 0.15\text{ s}$）取交集。
3. **（可选，默认关闭）整机 2D CoM 支撑矩形约束（4 行 + 2 行 $s_{\text{com}} \ge 0$）**：
   $$c_{\min} - s_{\text{com}} \le c_{xy} + \dot{c}_{xy}\Delta t_c + \frac{1}{2}\big(J_{\text{CoM},xy}\ddot{q} + \dot{J}_{\text{CoM},xy}\dot{q}\big)\Delta t_c^2 \le c_{\max} + s_{\text{com}}$$
   当前默认交由 CuRobo 规划层统一保证 CoM 裕度 + MuJoCo `base/tipping_detected` 兜底，避免 WBC 无障碍物信息时反向拉偏轨迹。

### 8.5 局限与后续演进方向

- **当前妥协实现的边界**：在当前慢速驻车抓取下，力矩远未饱和、QP 力矩约束很少激活，且底层高刚度 PD 掩盖了惯性前馈差异，因此肉眼与开环插值执行器（`use_wbc:=false`）差距很小。
- **未来升级方向**：
  - 若要在驻车控制层主动抑晃同时 100% 不破坏避障，应引入**沿路径时间缩放（Path Time-Scaling）**或**避障 CBF 约束**；
  - 若未来扩展至**边移动边抓取、重负载抗倾覆或柔顺力控装配**，则需升级为同进程 500 Hz–1 kHz 的**完整浮动基座动力学 QP-WBC**（`JointModelFreeFlyer`，决策变量扩展为 $(\ddot{q}, \tau, f_{c,1..4})$，显式约束四轮摩擦锥与最小正压力，并调低底层 PD 刚度或切换纯力矩模式）。
