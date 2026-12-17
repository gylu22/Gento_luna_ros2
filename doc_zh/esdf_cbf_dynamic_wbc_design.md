# Gento Luna 基于 CuRobo v2 ESDF 与二阶 CBF 的动态避障 WBC 设计方案

本文档结合对本地 **CuRobo v2 Fast** 源码中 ESDF 建图管线的实际调研，以及业界 **Task-Space Inverse Dynamics (TSID) + 2nd-Order Control Barrier Function (CBF) + 异步 ESDF** 工程实践，设计一套在 WBC 控制层同时实现 **末端位姿跟踪、零空间局部姿态优化与实时动态避障** 的可行架构，作为向高阶通用机器人控制系统过渡的技术蓝图。

---

## 1. 背景与核心矛盾

在上一阶段 `gento_luna_wbc` 的实测中暴露出一个经典矛盾：
- 当 WBC 不感知环境障碍物时，只要在控制层主动改写关节轨迹（例如增大躯干抑晃权重、叠加实时 CoM 拉回或末端柔顺修正），就极易偏离 CuRobo 预留的 `2.5 cm` 碰撞间隙，导致擦碰箱壁。
- 如果为了让 WBC 不撞箱壁而退回“纯忠实跟踪模式”（直接下发 `q_ref, dq_ref`），WBC 又失去了在线优化局部姿态和躲避突发动态障碍物的能力。

**破局关键**：在控制层引入与规划层完全同源的 **ESDF + 碰撞球**，将避障以 **二阶 CBF 线性不等式** 直接写入加速度级 QP，并配合“局部死锁 → 全局重规划”闭环。

---

## 2. CuRobo v2 自带 ESDF 机制调研总结

CuRobo v2 Fast 已在 `curobo/_src/perception/mapper/` 中内置了一套比传统 CPU/异步 nvblox 管线更轻、更快的 GPU 建图与 ESDF 引擎：

| 核心组件 | 源码位置 | 关键能力与优势 |
| :--- | :--- | :--- |
| **`Mapper`** | `curobo/_src/perception/mapper/mapper.py` | 统一体素建图门面，提供 `integrate(camera_observation / lidar_observation)`、`compute_esdf()`、`clear_region()`、`extract_mesh()`。 |
| **`BlockSparseESDFIntegrator`** | `curobo/_src/perception/mapper/integrator_esdf.py` | **块稀疏 TSDF（省 ~20× 显存）+ 稠密 PBA-ESDF**：使用 `seeding_method="gather"` + `ParallelBandingEDT`（或 `JumpFloodingEDT`），将 `Seed -> PBA -> Signed Distance` 整条管线打包进**单个 CUDA Graph（`_compute_esdf_graph`）**，无 CPU-GPU 同步；支持 `blend_esdf` 在截断距离内融合 TSDF 平滑近表面梯度。 |
| **静/动态障碍原生融合** | `integrator_esdf.py::update_static_obstacles()` | 将 `SceneData` 中的静态 `cuboids / meshes` 盖章写入 TSDF，并在每个 ESDF 体素中维护 1-bit `static_site_mask`（静态面与传感器观测重合时静态优先，不被深度噪声冲掉）；动态障碍通过 `frustum_decay` / `time_decay` 自动更新与淡出。 |
| **`RobotSegmenter`** | `curobo/_src/perception/robot_segmenter.py` | 复用同一套机器人碰撞球模型，直接将深度图中的机器人自身像素抠除，防止机械臂把自己写入 ESDF 造成自阻挡。 |
| **滑动窗口与目标屏蔽** | `compute_esdf(esdf_origin=..., semantic_filter=...)` & `clear_region()` | 支持以工作区/机器人为中心的局部高精度滑动窗口（如 `128^3 @ 1.5–2.0 cm`），并支持抓取/退离期按区域或语义快速屏蔽目标物。 |

---

## 3. 总体架构：三层异步-同步解耦闭环

采用 **“15–30 Hz GPU 异步统一建图 + 200–500 Hz CPU 实时任务空间 WBC + 死锁触发全局重规划”** 架构：

```mermaid
flowchart LR
    Cam["深度相机 / 仿真深度图"] --> Seg["RobotSegmenter (抠除自身)"]
    Scene["world_scene.yml (静态几何)"] --> Mapper["esdf_mapper_node (CuRobo Mapper, 15-30 Hz GPU)"]
    Seg --> Mapper
    Mapper -->|"局部 ESDF (共享内存 / 零拷贝)"| Planner["curobo_planner_node (全局重规划)"]
    Mapper -->|"局部 ESDF (双缓冲 CPU 视图)"| WBC["wbc_controller_node (200-500 Hz OSQP)"]
    Planner -->|"FollowJointTrajectory (q, dq, ddq)"| WBC
    WBC -->|"replan_required (局部死锁触发)"| Planner
    WBC -->|"joint_commands (q_cmd, dq_cmd, tau_ff)"| Sim["mujoco_sim_node / 真机 MIT 伺服"]
    Sim -->|"joint_states (100 Hz)"| WBC
```

### 各层职责划分
1. **感知建图层（`gento_luna_esdf_mapper`，15–30 Hz GPU）**：融合静态 `world_scene.yml` 与深度相机观测，通过 CUDA Graph 生成局部高精度 ESDF，零拷贝供 CuRobo 规划器使用，同时通过 POSIX 共享内存双缓冲异步提供给 CPU 侧 WBC。
2. **实时控制层（`gento_luna_wbc`，200–500 Hz CPU）**：在固定周期内同时完成 **6D 末端位姿跟踪 + 零空间姿态优化 + Top-$K$ 2nd-Order CBF 动态避障 + 力矩/关节/CoM 硬约束**，输出平滑且满足力矩限幅的 MIT 指令。
3. **全局规划层（`gento_luna_curobo`）**：提供无碰撞全局参考轨迹；当 WBC 检测到动态障碍挡死局部通道（CBF 持续激活且末端停滞超过阈值）时，基于**同一张最新 ESDF** 在 ~20 ms 内重规划绕行路径。

---

## 4. 核心数学模型（任务空间 + 零空间 + 二阶 CBF）

### 4.1 决策变量
$$x = \big[\ddot{q} \in \mathbb{R}^{22},\;\; s_{\text{col}} \in \mathbb{R}^{K}_{\ge 0},\;\; s_{\text{com}} \in \mathbb{R}^{2}_{\ge 0}\big]$$
其中 $K = K_{\text{env}} + K_{\text{self}}$（例如 $K_{\text{env}} = 8$ 个最近环境碰撞球 + $K_{\text{self}} = 4$ 对最近自碰撞球对），$s_{\text{col}}, s_{\text{com}}$ 为高惩罚非负松弛变量，保证极端突发工况下 QP 始终有解。

### 4.2 目标函数（软优先级分层）

| 优先级 | 任务项 | 数学形式 | 作用 |
| :---: | :--- | :--- | :--- |
| **1（安全松弛）** | 碰撞 / CoM 松弛惩罚 | $w_{\text{s,col}}\|s_{\text{col}}\|^2 + w_{\text{s,com}}\|s_{\text{com}}\|^2$ | 迫使松弛量趋近于 0，硬保安全 |
| **2（主任务）** | 6D 末端位姿跟踪 | $w_{\text{ee}}\,\|J_{\text{ee}}\ddot{q} + \dot{J}_{\text{ee}}\dot{q} - \ddot{x}_{\text{des}}\|_{W_{\text{ee}}}^2$<br>$\ddot{x}_{\text{des}} = \ddot{x}_{\text{ref}} + K_{p,x} e_x + K_{d,x}\dot{e}_x$ | 精确跟踪 CuRobo 末端参考轨迹（单臂 6D / 双臂 12D） |
| **3（零空间次任务）** | 局部姿态与构型优化 | $w_{\text{posture}}\,\|\ddot{q} - \ddot{q}_{\text{nom}}\|_{W_{\text{joint}}}^2$ | 在不偏离末端轨迹的零空间内优化肘部朝向、保持接近规划构型 |
| **4（平滑/抑晃正则）** | Jerk 平滑 + 躯干/头部抑晃 | $w_{\text{jerk}}\|\ddot{q} - \ddot{q}_{\text{prev}}\|^2 + w_{\text{body}}\|\ddot{q}_{\text{Leg}}\|^2 + w_{\text{head}}\|\ddot{q}_{\text{Head}}\|^2$ | 消除加速度毛刺，抑制大质量躯干对浮动底盘的惯性冲击 |

### 4.3 硬约束条件（双边线性不等式 $l \le Ax \le u$）

1. **环境动态避障（Top-$K_{\text{env}}$ 2nd-Order CBF）**：
   - 对 `gento_luna.yml` 中全部碰撞球（球心 $p_i(q)$，半径 $r_i$）在本地 ESDF 网格做**向量化三线性插值**，得到有符号距离 $d_i = \text{ESDF}(p_i) - r_i$ 与单位梯度 $n_i = \nabla\text{ESDF}(p_i) / \|\nabla\text{ESDF}(p_i)\|$。
   - 仅对进入激活距离（$d_i < d_{\text{act}}$，如 `6 cm`）且排名前 $K_{\text{env}}$ 近的球写入约束（未激活槽位填零行 + $l = -\infty$，保持 OSQP 固定 CSC 模板）：
     $$n_i^T J_{p,i}(q)\,\ddot{q} + s_{\text{col},i} \;\ge\; -n_i^T \dot{J}_{p,i}\dot{q} - k_d\,\dot{d}_i - k_p\,\big(d_i - d_{\text{safe}}\big)$$
2. **自碰撞避障（Top-$K_{\text{self}}$ 球-球解析 CBF）**：
   - 对双臂/臂-躯干间最近的 $K_{\text{self}}$ 对碰撞球 $(a, b)$，设连线单位向量 $n_{ab} = (p_a - p_b)/\|p_a - p_b\|$，距离 $d_{ab} = \|p_a - p_b\| - r_a - r_b$，相对雅可比 $J_{ab} = J_{p,a} - J_{p,b}$，施加同形式二阶 CBF：
     $$n_{ab}^T J_{ab}(q)\,\ddot{q} + s_{\text{col},ab} \;\ge\; -n_{ab}^T \dot{J}_{ab}\dot{q} - k_d\,\dot{d}_{ab} - k_p\,\big(d_{ab} - d_{\text{safe,self}}\big)$$
3. **关节力矩安全硬约束（22 行）**：
   $$-(1-\eta)\tau_{\max} \le M(q)\ddot{q} + h(q,\dot{q}) \le +(1-\eta)\tau_{\max}$$
4. **二阶关节位置 / 速度 / 加速度盒约束（22 行）** 与 **整机 2D CoM 支撑矩形约束（4 行）**（沿用现有实现）。

### 4.4 局部死锁检测与全局重规划衔接
CBF 属于局部反应式避障，无法全局绕路。WBC 监控以下判据：
- 存在活跃碰撞 CBF 约束（$d_{\min} < d_{\text{act}}$）；且
- 末端位置跟踪误差 $\|e_x\| > e_{\text{replan}}$（如 `4 cm`）或末端速度持续低于 $v_{\text{stall}}$ 超过 $T_{\text{stall}}$（如 `0.3 s`）。

触发后，WBC 保持安全悬停并上报 `REPLAN_REQUIRED`，上层协调器调用 `curobo_planner_node` 基于同一张最新 ESDF 快速重规划新路径。

---

## 5. 包边界与标准目录树

### 5.1 新建感知建图包 `src/perception/gento_luna_esdf_mapper`
独立于控制与规划包，禁止反向依赖上层模块：

```text
src/perception/gento_luna_esdf_mapper/
├── package.xml                          # 声明依赖（不依赖 control/planning）
├── setup.py / setup.cfg
├── resource/gento_luna_esdf_mapper
├── config/
│   └── esdf_mapper_params.yaml          # TSDF/ESDF 分辨率、窗口范围、衰减系数、相机话题
├── launch/
│   └── esdf_mapper.launch.py            # 启动 esdf_mapper_node，支持 namespace/use_sim_time
├── gento_luna_esdf_mapper/
│   ├── __init__.py
│   ├── esdf_pipeline.py                 # 纯算法核：封装 CuRobo Mapper + RobotSegmenter + 共享内存双缓冲
│   └── esdf_mapper_node.py              # ROS 2 Node：订阅深度图/joint_states，提供目标区域屏蔽服务
├── test/
│   └── test_esdf_pipeline.py            # 校验静态几何与合成深度融合后的 ESDF 距离与梯度精度
└── README.md
```

### 5.2 现有控制包 `src/control/gento_luna_wbc` 增量扩展
复用现有包，仅新增 3 个纯算法模块（不依赖 `rclpy`）：

```text
src/control/gento_luna_wbc/gento_luna_wbc/
├── esdf_query.py                        # 本地 CPU 3D ESDF 向量化三线性插值（距离 + 平滑梯度）
├── collision_cbf.py                     # 读取 gento_luna.yml 碰撞球，构建 Top-K 环境与自碰撞 2nd-Order CBF
└── task_space_wbc.py                    # 6D 末端跟踪 + 零空间姿态优化 + 固定模板 OSQP 统一求解
```

---

## 6. 节点、通信接口与关键参数设计

| 类别 | 名称 | 类型 | QoS / 默认值与说明 |
| :--- | :--- | :--- | :--- |
| **新建节点** | `esdf_mapper_node` | `gento_luna_esdf_mapper` | GPU 异步运行 `15–30 Hz` |
| **订阅 Topic** | `camera/depth/image_raw` | `sensor_msgs/msg/Image` | `SensorDataQoS`（Best Effort）；深度图输入 |
| **订阅 Topic** | `camera/depth/camera_info` | `sensor_msgs/msg/CameraInfo` | `SensorDataQoS`；相机内参 |
| **订阅 Topic** | `joint_states` | `sensor_msgs/msg/JointState` | `Reliable, Volatile, depth=10`；供 `RobotSegmenter` 抠除自身 |
| **发布 Topic** | `perception/esdf_meta` | `EsdfGridMeta.msg`（或 `Header` + 参数约定） | `Reliable, Transient Local, depth=1`；仅传 `origin / voxel_size / shape / shm_name / seq`，**体素数据走共享内存零拷贝** |
| **Service** | `perception/mask_esdf_region` | `gento_luna_interfaces/srv/UpdateObjectAttachment`（或区域屏蔽服务） | 抓取插入与松爪退离期屏蔽目标物 |
| **WBC 节点** | `wbc_controller_node` | `gento_luna_wbc` | 保持既有 `follow_joint_trajectory`、`joint_states`、`joint_commands`、`base/tipping_detected` 接口不变 |
| **WBC 新增参数** | `enable_esdf_cbf` / `esdf_cbf_top_k` / `self_cbf_top_k` | `bool / int / int` | 默认 `false`（支持开关对比）/ `8` / `4` |
| **WBC 新增参数** | `esdf_activation_dist_m` / `esdf_safe_dist_m` | `double / double` | 默认 `0.06` / `0.015` |
| **WBC 新增参数** | `cbf_kp` / `cbf_kd` / `cbf_slack_weight` | `double` | 二阶 CBF 刚度、阻尼与松弛惩罚权重 |
| **WBC 新增参数** | `enable_ee_task` / `weight_ee_pos` / `weight_ee_ori` | `bool / double / double` | 末端 6D 任务空间跟踪开关与权重 |

---

## 7. 创建命令与三阶段渐进实施路线

### 7.1 创建 `gento_luna_esdf_mapper` 命令
```bash
mkdir -p /home/kk/code/ros2/gento_luna_ros2/src/perception
cd /home/kk/code/ros2/gento_luna_ros2/src/perception

ros2 pkg create gento_luna_esdf_mapper \
  --build-type ament_python \
  --dependencies rclpy sensor_msgs geometry_msgs std_msgs tf2_ros ament_index_python gento_luna_description gento_luna_interfaces
```

### 7.2 渐进实施路线
1. **阶段 1（静态 ESDF + 任务空间 CBF 闭环验证）**：
   - 不接相机，先用 CuRobo `Mapper.update_static_obstacles(world_scene)` 生成 `1.5 cm` 局部 ESDF 共享给 `gento_luna_wbc`；
   - 开启末端 6D 跟踪 + 躯干抑晃 + Top-8 环境 CBF，验证在主动优化躯干姿态的同时，顺序抓取第二个物体绝不擦碰箱壁。
2. **阶段 2（仿真动态障碍物 + 深度图融合验证）**：
   - 在 MuJoCo 仿真中接入深度渲染或动态障碍测试体，启用 `Mapper.integrate(camera_obs)` + `RobotSegmenter`；
   - 验证 200–500 Hz WBC 实时避让移动障碍物，并在通道堵死时触发 CuRobo 基于同一 ESDF 全局重规划。
3. **阶段 3（真机深度相机对接）**：
   - 将 `camera/depth/image_raw` 与 TF 外参切换为实车头部/腕部深度相机话题，平滑迁移至真机。

---

## 8. 关键工程避坑提示

1. **严禁通过 ROS 话题直接发送 128³ 浮点 ESDF**：`128³ × 4 bytes ≈ 8.4 MB/帧`，30 Hz 走 DDS 序列化会打满 CPU 并破坏控制实时性；必须采用 **POSIX 共享内存（双缓冲原子切换）+ ROS 话题只发轻量元数据**。
2. **抓取插入与松爪退离期必须屏蔽目标物**：插入抓取与释放退离时，必须调用 `Mapper.clear_region()`（或临时屏蔽指尖球 `Arm_L10/11`、`Arm_R10/11` 的环境 CBF），否则 ESDF 梯度会把手指从物体旁推开；抓起后须将附着负载等效为末端碰撞球纳入 ESDF 查询。
3. **固定 OSQP 稀疏模板与松弛变量**：为保持 `< 1 ms` 原地更新性能，OSQP 的 `A` 矩阵须预留固定 `K_env + K_self` 行 CBF 槽位，且必须配备高权重非负松弛变量 $s_{\text{col}}$，防止动态障碍物逼近时与力矩/关节限幅冲突导致 QP 无解。
4. **控制层与底层 PD 刚度协同**：进入末端任务空间 + CBF 主动避障模式后，需适当调低底层 MIT 驱动器的位置刚度 $k_p$（让前馈力矩 $\tau_{\text{ff}}$ 主导运动），避免高刚度底层位置环与 CBF 产生对抗抖动。
