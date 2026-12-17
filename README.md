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
│   ├── gento_luna_trajectory_executor/   # 开环 FollowJointTrajectory 插值执行器与失稳中止联锁
│   └── gento_luna_wbc/                   # 500 Hz 固定基座 22-DOF 加速度级 QP-WBC（OSQP）与 MIT 前馈下发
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
- **Python / Conda 环境**：`pt210`（包含 PyTorch、CuRobo v2 Fast、MuJoCo、Pinocchio、OSQP、Warp）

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
  enable_com_support:=true \
  use_wbc:=false   # 设为 true 切换至 500 Hz 加速度级 QP-WBC 对比测试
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
       src/control/gento_luna_wbc/test \
       src/planning/gento_luna_curobo/test \
       src/planning/gento_luna_manipulation/test \
       --ignore=src/planning/gento_luna_manipulation/test/test_flake8.py \
       --ignore=src/planning/gento_luna_manipulation/test/test_pep257.py \
       --ignore=src/planning/gento_luna_manipulation/test/test_copyright.py -v
```

---

## WBC 控制层实现与演进考量

### 1. 当前实现（`gento_luna_wbc`）
在不考虑同时移动底盘的情况下，躯干在底盘不动的情况可以考虑只做 Fixed Base的动力学分析，mujoco 设置机器人为浮动底座，只做倾覆检测。
- **求解形式**：固定基座 22-DOF 单级加权严格凸加速度级逆动力学 QP（决策变量 $\ddot{q} \in \mathbb{R}^{22}$），基于 `Pinocchio 4.0` 计算 $M(q)$、$h(q,\dot{q})$ 与含 `base_Link` 质量的整机 CoM，通过 **OSQP 固定稀疏模板原地更新 + Warm-Start** 求解（实测单步耗时 **`~0.20 ms`**）。
- **闭环与接口**：WBC 以 **500 Hz** 运行（绝对时钟节拍 + 参考加速度低通滤波），仿真关节状态以 **100 Hz** 发布；采用忠实跟踪模式直接下发 $(q_{\text{ref}}, \dot{q}_{\text{ref}})$ 与满足力矩硬约束（$\pm 0.85\tau_{\max}$）的前馈力矩 $\tau_{\text{ff}} = M(q)\ddot{q}^* + h(q,\dot{q})$。`mujoco_sim_node` 收到非空 `effort` 时自动接管前馈、关闭内部非线性重复补偿；Bringup 通过 `use_wbc:=true/false` 一键 A/B 切换。

### 2. 加速度级 QP-WBC 暴露的局限
- **改轨与避障冲突**：WBC 不感知环境障碍物，若在 QP 中叠加躯干抑晃权重或强 CoM 约束去改写位置指令，易使路径偏离 CuRobo 预留的 `2.5 cm` 避障间隙，导致擦碰箱壁。
- **跨话题延迟与串联双环**：在 ROS 2 跨节点 100 Hz 状态反馈下，若采用外环虚拟 PD + 二次积分下发 $q_{\text{cmd}}$，易因通信延迟与拍频产生过冲或顿挫。
- **低速驻车场景收益有限**：当前慢速抓取下力矩远未饱和、QP 约束很少激活，且底层高刚度 PD 掩盖了惯性前馈收益；同时底层高频 $\tau_{\text{pd}}$ 未直接并入 QP 总力矩，仅靠 15% 余量隔离。

### 3. WBC 演进路线（TODO）
- [ ] **CuRobo v2 统一 ESDF 建图（`src/perception/gento_luna_esdf_mapper`）**：基于 CuRobo `Mapper`（块稀疏 TSDF + 单 CUDA Graph PBA-ESDF）与 `RobotSegmenter` 融合静态 `world_scene.yml` 和深度相机观测，通过 POSIX 共享内存双缓冲以 `15–30 Hz` 异步输出局部 ESDF（零拷贝供规划与控制共享）。
- [ ] **任务空间优化 + 动态避障 CBF（扩展 `gento_luna_wbc`）**：复用 `gento_luna.yml` 碰撞球在本地 ESDF 做 CPU 向量化三线性插值，在 OSQP 固定模板中引入 **6D 末端位姿跟踪 + 零空间姿态/躯干抑晃优化 + Top-$K$ 环境与自碰撞二阶 CBF**（配松弛变量及抓取/退离期目标屏蔽），解决改轨与避障冲突。
- [ ] **局部死锁 → 全局重规划闭环**：当动态障碍挡死通道触发 CBF 持续停滞时，WBC 上报 `REPLAN_REQUIRED`，由 `curobo_planner_node` 基于同一张最新 ESDF 快速全局重规划绕行（或结合沿路径时间缩放降速保安全）。
- [ ] **（远期）完整浮动基座动力学 QP-WBC**：面向**边移动底盘边抓取**、**重负载/高动态抗倾覆**或**末端柔顺力控装配**，将 Pinocchio 升级为 `JointModelFreeFlyer`，QP 决策变量扩展为 $(\ddot{q}, \tau, f_{c,1..4})$ 并纳入四轮摩擦锥与单轮最小正压力约束；同步下沉至 **500 Hz–1 kHz 同进程硬实时闭环**（低刚度 MIT PD 或纯力矩 $k_p=k_d=0$），补齐惯量/摩擦辨识与浮动基座状态估计。

---

## 技术文档

- [基于 CuRobo v2 ESDF 与二阶 CBF 的动态避障 WBC 设计方案](doc/esdf_cbf_dynamic_wbc_design.md)
- [加速度级 QP-WBC 控制层设计方案](doc/acceleration_level_qp_wbc_design.md)
- [顺序抓取与放置全流程指南（含 CoM 约束与候选生成规则）](doc/sequential_pick_and_place_guide.md)
- [IK 与 TrajOpt 近邻种子机制详解](doc/ik_trajopt_seeding_for_natural_motion.md)
- [抓取轨迹自然性问题分析](doc/grasp_trajectory_naturalness_analysis.md)
- [Conda + ROS 2 Humble 环境配置说明](doc/conda_ros2_humble_python_environment.md)

