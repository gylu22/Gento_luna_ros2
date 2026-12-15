# Gento Luna ROS 2 Manipulation

基于 **ROS 2 Humble** 的 **Gento Luna** 22-DOF 轮式双臂人形机器人抓取与搬运仿真系统。  
项目集成 **CuRobo v2 Fast**（GPU 加速全身避障与轨迹优化）、**MuJoCo**（浮动基座物理仿真与接触抓取）以及 **Pinocchio**（动力学非线性项与重力前馈），实现了从单臂抓取放置、多物体顺序搬运到双臂协同抓放的完整闭环流程。

---

## 演示视频（Demo Videos）

### 1. 单臂抓取与放置（Single-Arm Pick & Place）
单臂自动多候选抓取位姿生成 → 自由空间避障接近 → 笛卡尔插入夹紧与负载挂载 → 抬升搬运 → 桌面放置与退离 → 返回待机姿态。

<img src="assets/images/single_arm_pickup_place.webp" alt="Single-Arm Pick & Place" width="600">

> 视频：[single_arm_pickup_place.mp4](assets/videos/single_arm_pickup_place.mp4)

### 2. 多物体顺序单臂抓取与放置（Sequential Multi-Object Pick & Place）
依次从箱体内连续抓取多个方块并放置到侧方桌面不同工位，全部完成后统一回到待机姿态。

<img src="assets/images/seq_single_arm_pickup_place_v2.webp" alt="Single-Arm Pick & Place" width="600">

> 视频：[seq_single_arm_pickup_place_v2.mp4](assets/videos/seq_single_arm_pickup_place_v2.mp4)

### 3. 双臂协同抓取与放置（Dual-Arm Pick & Place v1）
双臂同步接近预抓取位姿 → 单臂依次完成插入、夹紧与离底抬升（消除底面支撑干扰）→ 双臂同步搬运放置（不可达时自动降级为交替放置并保持滑脱监控）。

<img src="assets/images/dual_arm_pickup_place_v1.webp" alt="Single-Arm Pick & Place" width="600">

> 视频：[dual_arm_pickup_place_v1.mp4](assets/videos/dual_arm_pickup_place_v1.mp4)

---

## 系统架构与工作空间目录

工作空间按 ROS 2 工程分层规范组织在 `src/` 下：

```text
src/
├── interfaces/
│   └── gento_luna_interfaces/            # 自定义 msg / srv / action 接口定义
├── description/
│   └── gento_luna_description/           # URDF、MJCF、Mesh、RViz 与统一场景 world_scene.yml
├── simulation/
│   └── gento_luna_mujoco_sim/            # MuJoCo 浮动基座仿真、Pinocchio 动力学前馈、接触抓取与倾覆监控
├── planning/
│   ├── gento_luna_curobo/                # CuRobo v2 Fast 全身/笛卡尔/抓取规划服务端（含 CoM 支撑约束）
│   └── gento_luna_manipulation/          # 单臂/顺序/双臂抓取放置任务状态机与客户端
├── control/
│   └── gento_luna_trajectory_executor/   # FollowJointTrajectory 插值执行器与失稳中止联锁
└── bringup/
    └── gento_luna_bringup/               # 系统级 Launch 启动组合
```

---

## 核心功能特性

- **全身运动规划与自然姿态优化**：在 22-DOF（6-DOF 腿/躯干 + 双 7-DOF 臂 + 2-DOF 头部）空间中，通过基于当前状态的近邻姿态 IK 种子与分部位加权筛选，结合 `plan_cspace` 与局部笛卡尔延拓，显著减少绕大圈、翻肘与躯干异常扭动。
- **质心（CoM）稳定约束与倾覆联锁保护**：
  - 规划层启用 CuRobo 2D 质心支撑多边形约束（`enable_com_support` 可通过启动参数开关，便于对比实验）；
  - 仿真监控层基于 MuJoCo 整机 `subtree_com` 实时计算 CoM 支撑裕度、底盘倾角与四轮接地力，一旦越界或双轮离地即发布 `base/tipping_detected`，触发执行器立即中止轨迹并保持当前姿态。
- **物理接触驱动的抓取与负载同步**：基于 MuJoCo 双指持续接触力确认真实抓紧、执行期周期性滑脱检测（`CHECK_GRASP`），并同步维护 CuRobo 规划器中的附着负载碰撞模型。
- **配置驱动的多候选抓取生成**：通过 `grasp_templates.yaml` 自动将物体位姿扩展为竖直对齐的多偏航角候选抓取位姿，支持固定位姿与自动多候选模式切换。
- **动力学前馈预留**：仿真节点集成 Pinocchio 固定基座非线性项 $C(q,\dot{q})\dot{q} + g(q)$ 前馈补偿，为后续引入全身运动控制（WBC）层奠定基础。

---

## 快速开始

### 1. 环境依赖
- **ROS 2**：Humble (`/opt/ros/humble`)
- **Python / Conda 环境**：`pt210`（包含 PyTorch、CuRobo v2 Fast、MuJoCo、Pinocchio、Warp）

### 2. 编译工作空间
```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

### 3. 启动仿真与规划栈
```bash
conda activate pt210
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 launch gento_luna_bringup mujoco_simulation_bringup.launch.py \
  enable_viewer:=true \
  enable_com_support:=true
```

### 4. 运行抓取任务
在另一个终端中执行（或按需编辑根目录的 `run.sh`）：
```bash
# 运行脚本中的默认任务
bash ./run.sh
```

### 5. 运行单元测试
```bash
conda activate pt210
source /opt/ros/humble/setup.bash
source install/setup.bash

pytest src/simulation/gento_luna_mujoco_sim/test \
       src/control/gento_luna_trajectory_executor/test \
       src/planning/gento_luna_curobo/test \
       src/planning/gento_luna_manipulation/test \
       --ignore=src/planning/gento_luna_manipulation/test/test_flake8.py \
       --ignore=src/planning/gento_luna_manipulation/test/test_pep257.py \
       --ignore=src/planning/gento_luna_manipulation/test/test_copyright.py -v
```

---

## 后续规划：WBC 控制层（TODO）

当前 MuJoCo 驱动采用 `PD + Pinocchio 非线性项前馈 + 事后力矩截断`。针对真机**驻车作业（轮子移动与身体作业分离）**和 **MIT 力位混合接口 `(q_des, dq_des, kp, kd, tau_ff)`** 的前提，后续计划在 `src/control/` 中引入**固定基座 22 维加速度级逆动力学 QP-WBC**（以关节加速度 $\ddot{q} \in \mathbb{R}^{22}$ 为决策变量），用统一优化替代开环插值与事后截断：

- [ ] **构建 22-DOF 加速度级 QP-WBC 核心求解器**：基于固定基座 Pinocchio 计算 $M(q)$ 与 $h(q,\dot{q}) = C(q,\dot{q})\dot{q} + g(q)$，接入 CuRobo 轨迹参考 $(q_{\text{ref}}, \dot{q}_{\text{ref}}, \ddot{q}_{\text{ref}})$（及可选末端任务空间跟踪），在线求解最优关节加速度 $\ddot{q}^*$。
- [ ] **将力矩安全限幅与关节限位纳入 QP 硬约束**：以线性约束 $\tau_{\min} + \tau_{\text{margin}} \le M(q)\ddot{q} + h(q,\dot{q}) \le \tau_{\max} - \tau_{\text{margin}}$ 及二阶关节位置/速度/加速度边界取代事后单轴硬截断，在力矩逼近上限时多关节协同降速、保持末端方向不失真。
- [ ] **加入局部轨迹平滑与抑晃正则项**：在 QP 目标函数中引入 Jerk 平滑项 $\|\ddot{q} - \ddot{q}_{\text{prev}}\|^2$ 与躯干/腿部加速度惩罚项 $\|\ddot{q}_{\text{Leg}}\|^2$，减小大质量躯干加减速对浮动底盘的惯性冲击。
- [ ] **引入实时 2D CoM 雅可比约束**：利用 Pinocchio 整机 CoM 雅可比在控制周期内构建支撑矩形线性约束，与规划层 CoM 约束及 MuJoCo 倾覆监控形成双层安全防线。
- [ ] **对接 MIT 力位混合下发与防风卷积分**：由 $\ddot{q}^*$ 计算前馈力矩 $\tau_{\text{ff}} = M(q)\ddot{q}^* + h(q,\dot{q})$，并按控制周期 $\Delta t$ 积分出 $(q_{\text{cmd}}, \dot{q}_{\text{cmd}})$（对 $q_{\text{cmd}} - q_{\text{meas}}$ 做安全钳位防积分饱和），统一适配 MuJoCo 仿真与真机接口。
- [ ] **（远期扩展）浮动基座动力学 WBC**：面向边移动边抓取、重负载或柔顺接触力控场景，平滑扩展为包含四轮接触力与摩擦锥约束的 `JointModelFreeFlyer` 动力学 WBC。

---

## 技术文档

- [顺序抓取与放置全流程指南（含 CoM 约束与候选生成规则）](doc/sequential_pick_and_place_guide.md)
- [IK 与 TrajOpt 近邻种子机制详解](doc/ik_trajopt_seeding_for_natural_motion.md)
- [抓取轨迹自然性问题分析](doc/grasp_trajectory_naturalness_analysis.md)
- [Conda + ROS 2 Humble 环境配置说明](doc/conda_ros2_humble_python_environment.md)
