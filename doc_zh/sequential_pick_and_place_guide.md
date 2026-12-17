# Gento Luna 顺序多方块抓取放置（Sequential Pick & Place）工程总结与避坑指南

本文档总结当前 `gento_luna_ros2` 工作空间中**单臂顺序多方块抓取、搬运放置与回待机姿态**的完整架构、关键实现细节、运动“绕大圈/反直觉”的根因与解决方案，以及实际调试中验证过的工程避坑点。

---

## 1. 整体架构与顺序抓取流程

系统采用**分层解耦**设计：顶层客户端负责多任务编排与回待机，协调器节点负责单次抓取/放置状态机，CuRobo v2 负责全身避障与 CoM 约束规划，MuJoCo + Pinocchio 负责物理仿真与动力学前馈。

```mermaid
flowchart TD
    A["multi_pick_and_place_client<br/>读取 multi_pick_place_demo.yaml"] --> B["遍历任务队列 task i / N"]
    B --> C["grasp_object Action<br/>张开夹爪 → 禁用目标障碍 → 自动生成/接收候选<br/>→ 接近 → 实测状态重规划插入 → 闭合夹爪<br/>→ 物理接触确认 ATTACH → 规划器挂载体 → 带载抬升"]
    C --> D["按抓取姿态 + 工作空间方位角差<br/>自动对齐 place_pose 朝向<br/>(match_grasp_orientation=true)"]
    D --> E["place_object Action<br/>CHECK_GRASP → 搬运至预放置点 → 笛卡尔下降<br/>(全程防滑脱监控) → 开爪稳定<br/>→ 读取 scene/object_states 实测位姿 DETACH<br/>→ 仿真解绑 → 笛卡尔撤离"]
    E --> F{"是否还有下一个方块?"}
    F -- "是 (return_home_between_tasks=false)" --> B
    F -- "否 (全部完成)" --> G["return_to_standby<br/>plan_whole_body (GOAL_TYPE_JOINT_STATE)<br/>失败时经上方空旷点两段解缠回待机"]
```

### 各层职责与核心文件

| 层级 | 核心文件 | 职责说明 |
| :--- | :--- | :--- |
| **接口层** | `src/interfaces/gento_luna_interfaces/action/GraspObject.action`<br/>`src/interfaces/gento_luna_interfaces/action/PlaceObject.action` | 定义抓取与放置事务接口；回待机姿态刻意不放入 `PlaceObject`，保持原子性 |
| **场景层** | `src/description/gento_luna_description/config/world_scene.yml` | 仿真与规划共用唯一场景真值；包含箱子、双侧边桌、4 个动态方块及 `noslip_iterations` / 摩擦参数 |
| **任务协调层** | `src/planning/gento_luna_manipulation/gento_luna_manipulation/grasp_task_coordinator_node.py` | 提供 `grasp_object` 与 `place_object` 两个互斥 Action Server，订阅 `scene/object_states` |
| **候选生成层** | `src/planning/gento_luna_manipulation/gento_luna_manipulation/grasp_candidate_generator.py`<br/>`src/planning/gento_luna_manipulation/config/grasp_templates.yaml` | 从实时物体位姿按 YAML 模板自动展开多候选抓取位姿（`num_goalset <= 16`） |
| **客户端编排层** | `src/planning/gento_luna_manipulation/gento_luna_manipulation/pick_and_place_client.py`<br/>`src/planning/gento_luna_manipulation/gento_luna_manipulation/multi_pick_and_place_client.py`<br/>`src/planning/gento_luna_manipulation/config/multi_pick_place_demo.yaml` | 单物体与多物体顺序编排、放置朝向方位角对齐、两段式回待机兜底 |
| **规划层** | `src/planning/gento_luna_curobo/config/planner_params.yaml`<br/>`src/planning/gento_luna_curobo/config/gento_luna.yml` | CuRobo v2 全身规划、GoalSet IK、CoM 支撑域约束（`enable_com_support`） |
| **仿真与控制层** | `src/simulation/gento_luna_mujoco_sim/gento_luna_mujoco_sim/scene.py`<br/>`src/simulation/gento_luna_mujoco_sim/config/mujoco_sim_params.yaml` | MuJoCo 浮动基座仿真、Pinocchio 动力学前馈、手指 `condim=4` 扭转摩擦、防滑脱监控 |
| **快捷脚本** | `run.sh`、`run_demo.sh` | 自动激活 `pt210` conda 环境、`source` ROS 2 并运行单物体 / 3 方块连续 Demo |

---

## 2. 关键机制与参数细节

### 2.1 自动多候选抓取 vs 固定位姿双模式
- **服务端开关**：`enable_auto_grasp_candidates`（Launch 默认 `true`，可在 `mujoco_simulation_bringup.launch.py` 启动时设为 `false` 强制禁用）。
- **客户端开关**：
  - 传入 `--auto-candidates`（或 Demo YAML 中不写 `candidates`）：发送空 `grasp_candidates=[]`，协调器从 `scene/object_states` 读取目标实时位姿，按 `grasp_templates.yaml` 展开为多候选送入 CuRobo `plan_grasp_motion`。
  - 传入 `--candidate X Y Z QW QX QY QZ`：直接走固定位姿抓取，向后兼容所有旧命令。
- **世界竖直对齐（`align_to_world_z: true`）**：展开顶抓候选时只提取物体的位置与绕世界 Z 轴的 `yaw`，忽略物体微小俯仰/翻滚，防止斜放物体导致顶抓撞箱底。
- **CUDA Graph 兼容性**：CuRobo 启动 `warmup()` 时已按 `max_goalset=16` 分配 buffer 并捕获 CUDA Graph；运行时只要 `1 <= num_goalset <= 16`，CuRobo 内部会自动 padding 复用同一张 CUDA Graph，不会触发重捕获。

### 2.2 抓取候选位姿生成与放置旋转推导规则

#### A. 抓取候选位姿生成（`grasp_candidate_generator.py` + `grasp_templates.yaml`）
输入 `scene/object_states` 实时发布的物体位姿 $(p_{\text{obj}}, q_{\text{obj}})$：
1. **世界竖直对齐**：因 `align_to_world_z: true`，仅从 $q_{\text{obj}}$ 提取绕世界 $+Z$ 轴的偏航角 $\psi_{\text{obj}}$，构造参考旋转 $q_{\text{ref}} = R_z(\psi_{\text{obj}})$，忽略物体微小俯仰/翻滚。
2. **绕竖直轴对称展开**：以基准顶抓模板 `base_grasp_in_object: [0.0, 0.0, 0.01, 0.7071068, 0.7071068, 0.0, 0.0]` 为基准，当前方块配置 `tilt_angles_deg: [0.0]`（纯竖直、不倾斜）、`yaw_angles_deg: [0.0, 180.0]`（可按需扩展为 4 方向 `[0.0, 90.0, 180.0, 270.0]`），按零倾角优先顺序展开：
   $$q_{\text{rot}} = q_{\text{ref}} \otimes R_z(\text{yaw})$$
   $$p_{\text{grasp}} = p_{\text{obj}} + q_{\text{rot}} \cdot \Delta p_{\text{base}}, \qquad q_{\text{grasp}} = q_{\text{rot}} \otimes q_{\text{base}} \otimes R_{z,\text{local}}(\text{tilt})$$
   - 以正放的 `target_cube` `[1.00, 0.20, 0.73]` 为例，生成 2 个纯竖直顶抓候选：`yaw = 0°`（`[1.00, 0.20, 0.74, 0.7071, 0.7071, 0, 0]`）与 `yaw = 180°`（`[1.00, 0.20, 0.74, 0, 0, -0.7071, -0.7071]`）。
3. **粗筛与截断**：剔除 $z < \text{min\_tcp\_z\_m}$ (`0.71 m`) 的过低候选，截断至 `max_grasp_candidates = 16`，送入 CuRobo `plan_grasp_motion` 并行 GoalSet 优选，输出实际选中的 `selected_grasp_pose`。

#### B. 由选中抓取姿态推导放置旋转（`pick_and_place_client.py` `_match_place_orientation`）
在 `match_grasp_orientation: true` 时，收到 `grasp_object` 返回的 `selected_grasp_pose` 后动态决定 `place_pose` 旋转，避免搬运时手腕反拧绕大圈：
1. 计算抓取点与放置点相对机身中心 `base_Link` 的水平方位角：
   $$\theta_{\text{grasp}} = \text{atan2}(y_{\text{grasp}}, x_{\text{grasp}}), \qquad \theta_{\text{place}} = \text{atan2}(y_{\text{place}}, x_{\text{place}})$$
2. 计算方位角差 $\Delta\theta = \text{wrap}(\theta_{\text{place}} - \theta_{\text{grasp}})$，并按正方形 `90°` 对称步长取整吸附：
   $$\Delta\theta_{\text{snap}} = \text{round}\!\left(\frac{\Delta\theta}{90^\circ}\right) \times 90^\circ$$
3. 在选中抓取姿态上左乘绕世界 $+Z$ 轴旋转：
   $$q_{\text{place}} = R_z(\Delta\theta_{\text{snap}}) \otimes q_{\text{selected}}$$
   - 例如从 `+x` 箱子 `(1.00, 0.20)`（$+11.3^\circ$）选中 `yaw = 180°` 后搬到 `+y` 左桌 `(0.16, 0.84)`（$+79.2^\circ$），$\Delta\theta_{\text{snap}} = +90^\circ$，放置姿态自动转为 `yaw = 270°`（`[0.5, 0.5, -0.5, -0.5]`），既保持手腕相对前臂几乎零拧转，又使方块四边与桌面边缘正交对齐。

### 2.3 放置释放与场景同步顺序
`place_object` 严格按以下顺序执行，避免规划器与仿真状态撕裂：
1. `CHECK_GRASP` 确认物理双指接触有效；
2. 搬运至 `pre_place_pose`（`plan_whole_body`）与笛卡尔下降至 `place_pose`（`plan_cartesian_path`）全程启用周期性防滑脱监控；
3. 到达放置点后先关闭滑脱监控，再张开夹爪并等待 `gripper_settle_sec`（`0.3 s`）让物体稳落桌面；
4. 读取 `scene/object_states` 中的**最新实测物体位姿**，调用规划器 `update_object_attachment(DETACH, use_object_pose=True)` 将方块重新放回 CuRobo 静态障碍物场景；
5. 调用仿真 `set_simulated_attachment(DETACH)` 清除抓取监控；
6. 规划并执行空载笛卡尔撤离（`post_place_retreat`）。

### 2.4 回待机两段式兜底
在 `pick_and_place_client.py` 的 `return_to_standby()` 中：
- 优先直接调用 `plan_whole_body(GOAL_TYPE_JOINT_STATE, max_attempts=10)` 回到 `gento_luna.yml` 中定义的 22 关节待机姿态；
- 若连续多轮抓取后关节累计偏转过大导致单步 TrajOpt 失败，自动先通过 `GOAL_TYPE_TOOL_POSE` 移动到工作空间上方空旷过渡点 `(0.42, ±0.35, 1.25)` 完成手臂解缠，再回到待机姿态。

---

## 3. 运动“绕大圈 / 反直觉”的根因分析与解决方法

在 22 自由度全身规划（6 腿腰 + 双 7 臂 + 2 头）的连续抓放场景中，出现“绕大圈、甩臂、拧腕”主要有 4 个根因：

### 根因 1：抓取朝向与放置朝向不匹配导致的“空中拧腕 / 大臂翻转”（已解决，收益最大）
- **现象**：从 `+x` 箱子搬到 `+y` 左桌时，即便抓取与放置都写死相同世界四元数（如 `yaw=180°`），当手臂向左摆动 `+90°` 面向左桌时，保持世界系朝向不变等价于**手腕相对前臂反拧 `-90°`**；若写死 `yaw=0°` 而抓取选了 `yaw=180°`，更会强行空中旋转 `180°`。这很容易撞到腕关节限位，迫使 `Joint1_L` 发生 `170°~200°` 的大幅翻转甩臂。
- **已实施解法**：在 `pick_and_place_client.py` 中新增 `_match_place_orientation()`，计算放置点与抓取点相对机身中心的水平方位角差 $\Delta\theta = \text{atan2}(y_{\text{place}}, x_{\text{place}}) - \text{atan2}(y_{\text{grasp}}, x_{\text{grasp}})$，按对称方块 `90°` 吸附并绕世界 `+Z` 旋转抓取姿态作为放置姿态（支持 `--keep-place-orientation` 或 YAML `match_grasp_orientation: false` 关闭）。
- **实测效果（RTX 4090 D，3 方块顺序 Demo）**：
  - 改进前：搬运段单关节最大行程 **`2.87 ~ 3.47 rad`（165°~199°）**，单段耗时 `6.2~7.1 s`；
  - 改进后：搬运段单关节最大行程降至 **`0.56 ~ 0.79 rad`（32°~45°）**，前两段耗时降至 `2.9~3.6 s`，动作明显平滑自然。

### 根因 2：跨箱壁搬运抬升高度不足 / 缺少中间引导点
- **现象**：左侧箱壁 `bin_left` 顶高 `1.15 m`。若 `lift_offset` 仅 `0.20 m`（方块中心在 `z=0.94 m`，仍低于箱壁 `21 cm`），`plan_whole_body` 为了在单段 TrajOpt 内同时跨过箱壁和避开机身，容易走出先回撤再斜拉的大弧线，甚至擦碰箱壁导致掉物。
- **已实施/后续解法**：
  - 已将 `multi_pick_place_demo.yaml` 的 `lift_offset` 提高至 `0.26 m`；
  - 后续若箱壁更高或环境更拥挤，可在出箱与回箱前插入显式的高空过渡点（Via-point，使 `z > 1.18 m`），把绕箱壁拆分为两段简单运动。

### 根因 3：连续多轮不回待机导致的冗余构型分支漂移
- **现象**：`return_home_between_tasks: false` 时，第 1 轮结束手臂停在左桌偏转构型，第 2、3 轮直接从桌面构型反手回箱，多随机种子 IK 有时会切到肘部翻转的另一构型分支，累计多轮后出现大角度关节偏移（曾观测到回待机时 `Joint1_L` 差值达 `-3.89 rad`）。
- **已实施/后续解法**：
  - 已加入两段式 `return_to_standby` 兜底，确保末尾安全回待机；
  - 后续若希望每轮之间也彻底避免构型漂移，可在 YAML 开启 `return_home_between_tasks: true`，或在两轮之间增加一个轻量的胸前中立过渡关节位。

### 根因 4：CoM 质心支撑约束与非主动臂联动
- **现象**：开启 `enable_com_support: true` 后，左臂向 `+x` 或 `+y` 远端伸出时，规划器会主动调动右臂反向配重或腰腿后仰以维持质心在轮底支撑域内；且为满足跨工作空间搬运，将 `inactive_arm_max_delta_rad` 放宽至 `0.80 rad`，视觉上可能显得右臂/腰部动作幅度偏大。
- **调优建议**：可通过启动参数 `enable_com_support:=false` 对比轨迹差异；长期可在 `gento_luna.yml` 中进一步拉开腿腰/右臂与主动左臂的 `cspace_distance_weight` 层级，并把非主动臂硬截断升级为“小阈值优先 + 最小偏移兜底”。

---

## 4. 质心支撑域（CoM）约束边界与 IK / TrajOpt 判定机制

该约束配置于 `src/planning/gento_luna_curobo/config/planner_params.yaml`，并在 `src/planning/gento_luna_curobo/gento_luna_curobo/backend.py` 的 `_apply_com_support()` 中注入到 CuRobo v2 的 `ik_solver_config` 与 `trajopt_solver_config`（同时开启 `transition_model_cfg.compute_com = True`），可通过启动参数 `enable_com_support:=true/false` 一键开关。

### 4.1 约束的物理边界与有效边界（`base_Link` 水平 2D 平面）

原始轮底支撑矩形为 `com_support_bounds_m: [-0.23, 0.23, -0.205, 0.205]`。CuRobo（`compute_box_halfspaces`）会将每条边向内缩进 `margin`，形成**软代价**与**硬约束**两层边界：

| 层级 | Rollout 配置项 | 向内缩进 `margin` | 实际生效的 2D 矩形范围（`base_Link`） | 数学形式与作用 |
| :--- | :--- | :--- | :--- | :--- |
| **软代价边界** | `cost_cfg.com_support_cfg` | `0.03 m` (`com_support_margin_m`) | $x \in [-0.20,\; +0.20]\text{ m}$<br/>$y \in [-0.175,\; +0.175]\text{ m}$ | 越界后施加二次平滑惩罚 $40.0 \cdot \sum \max(d_i, 0)^2$，且全区域叠加向中心 $(0,0)$ 的弱吸引项 $1.0 \cdot \|c_{2d}\|^2$（`com_support_center_weight = 1.0`） |
| **硬约束边界** | `constraint_cfg.com_support_cfg` | `0.015 m` (`com_support_constraint_margin_m`) | $x \in [-0.215,\; +0.215]\text{ m}$<br/>$y \in [-0.19,\; +0.19]\text{ m}$ | `convert_to_binary = True`、`center_weight = 0.0`、`weight = 100.0`，用于可行性（`feasible`）硬判定 |

### 4.2 Rollout 中判定 CoM 约束成立的标准

在 CuRobo v2 的 `ComSupportCost.forward()` 与 `CostsAndConstraints.get_feasible()` 中：
1. 将机器人全身 3D 质心投影到 `base_Link` 水平面 $c_{2d} = (c_x, c_y)$，对硬约束矩形的 4 条外法向半空间计算有符号距离 $s_i = n_i^T c_{2d} - b_i$（区域内 $\le 0$，区域外 $> 0$）。
2. 在 `constraint_cfg`（`convert_to_binary = True`）下：
   - 当 $\max_i s_i \le 0$（即 $c_x \in [-0.215, 0.215]\text{ m}$ 且 $c_y \in [-0.19, 0.19]\text{ m}$）时，约束值为 **`0.0`**；
   - 只要任一方向越界（$\max_i s_i > 0$），该时间步的约束值跳变为 **`100.0`**。
3. `RolloutMetrics` 通过 `get_feasible()` 判断 **`sum_constraint <= 0.0`**。由于所有约束项非负，等价于 **CoM 约束值必须严格为 `0.0`**（零容忍）才判定成立。

### 4.3 在 IK 与 TrajOpt 中的差异

`ik_solver_config` 与 `trajopt_solver_config` 的优化 rollout 与评估 rollout（`metrics_rollout`）注入了完全相同的参数配置，核心区别在于时间维度（`horizon`）：

- **在 IK 中（单构型，`horizon = 1`）**：
  - **优化阶段**：软代价将候选关节解的质心往中心和内缩 `0.03 m` 的安全区拉；
  - **成立标准**：仅检查**目标这 1 个静态构型**的 2D 质心是否落在 $[-0.215, 0.215] \times [-0.19, 0.19]\text{ m}$ 内；若 `com_support` 约束为 `0.0`（且碰撞与位姿达标），即判为可行解。
- **在 TrajOpt 中（整条轨迹，`horizon = T`，通常 32 步）**：
  - **优化阶段**：对轨迹上**每一个离散时间步 $t \in [0, T-1]$** 计算 CoM 软代价，约束整个运动过程不倾覆；
  - **成立标准**：要求**从起点 $t=0$ 到终点 $t=T-1$ 的每一个时间步**的 2D 质心全部落在 $[-0.215, 0.215] \times [-0.19, 0.19]\text{ m}$ 内（所有时间步 `com_support` 约束均为 `0.0`）。
  - **工程注意**：只要轨迹中**任意一个时间步**（包括 `t=0` 起点本身）越过硬约束边界，整条种子轨迹就会被判 `feasible = False`。因此规划起点若已处于质心裕度 `< 0.015 m` 的姿态，TrajOpt 会直接返回 `successful_seeds=0`。

---

## 5. 工程避坑清单（Pitfalls & Troubleshooting）

1. **修改 YAML 后未重新构建导致配置不生效**
   - `ament_python` 会把 `config/*.yaml` 复制到 `build/` 再软链到 `install/`，修改 `grasp_templates.yaml`、`multi_pick_place_demo.yaml`、`manipulation_sim.yaml`、`planner_params.yaml` 或 `world_scene.yml` 后，**必须重新执行 `colcon build --packages-select <pkg> --symlink-install`** 并重启 launch。
2. **MuJoCo 搬运过程中物体微滑、打转甚至掉落**
   - **不要盲目增大夹爪 `kp`**：MJCF 中 `act_Arm_L10_Joint` 的 `kp=20000` 已经极高，夹紧力受 `forcerange`（`gripper_max_effort_n`，现为 `25 N`）限幅，加大 `kp` 无效且易震荡。
   - **真正关键的是接触求解参数**：原始 MJCF 指尖碰撞体为 `capsule`（线接触），在 `noslip_iterations: 0` 和默认 `condim=3`（扭转摩擦不生效）下极易产生数值蠕滑和指间打转。现已通过 `world_scene.yml`（`noslip_iterations: 8`、`friction: [1.2, 0.08, 0.002]`）和 `scene.py`（为四根手指注入 `condim="4"` 与扭转摩擦 `0.08`）显著改善；若需进一步治本，可将指尖碰撞体从 `capsule` 改为扁平 `box` 指垫。
3. **`stop_on_failure: false` 引发的“半空松爪”连锁反应**
   - 若某轮搬运因滑脱保护中止且 `stop_on_failure: false`，客户端会立刻进入下一轮 `grasp_object`，而 `grasp_object` 第一步就是 `opening_gripper`，会直接把手里还夹着的物体在半空松掉，并污染桌面障碍物导致后续任务绕大弯。因此默认保持 `stop_on_failure: true`。
4. **箱内方块间距与桌面放置槽位间距不足**
   - `target_cube` 边长 `0.06 m`，夹爪张开 `0.08 m` + CuRobo 碰撞激活距离 `0.025 m`。箱内相邻方块中心距建议 `>= 0.18 m`，桌面放置槽位中心距建议 `>= 0.16 m`（每个方块 `DETACH` 后立刻变成 CuRobo 静态障碍物）。
5. **桌面槽位过于靠后导致 CoM 裕度不足、回待机规划失败**
   - 当最后一个放置槽位位于 `x < 0`（如 `x=-0.08, y=0.85`）时，机身向后左侧伸展会导致质心裕度降至 `~0.011 m`，落入 `com_support_constraint_margin_m: 0.03 m` 违规区，导致起点本身违规从而 `return_to_standby` 失败。将 3 个槽位排布在 `x = [0.32, 0.00, 0.16], y = 0.84`（最后一个落在桌面中心最舒适区）可避免此问题。
6. **不同 GPU 架构首次启动 Warmup 超时**
   - 更换 GPU 架构（如 RTX 4090 D `sm_89` 切换至 RTX 3060 `sm_86`）时，Warp 首次需要重新 JIT 编译 CUDA kernel，warmup 可能耗时 `80~120 s`（编译缓存到 `~/.cache/warp/` 后恢复为 `~35 s`）。
7. **换新场景时的通用性边界**
   - **非对称/定向物体**：关闭 `match_grasp_orientation`（YAML 设 `false` 或命令行传 `--keep-place-orientation`）；
   - **长方体/圆柱体**：`_match_place_orientation` 当前默认 `yaw_symmetry_rad = 90°`，换长方体/圆柱时可改为 `180°` / `0°`；
   - **货架侧抓或不同高度环境**：同步更新 `grasp_templates.yaml` 中的 `min_tcp_z_m`、`base_grasp_in_object` 以及 `multi_pick_place_demo.yaml` 的偏移方向与高度；
   - **重物（> 0.5 kg）**：需进一步在 `ATTACH` 时同步负载质量到 CuRobo CoM 模型与 Pinocchio 动力学前馈。

---

## 6. 快速运行命令

```bash
# 终端 1：启动 MuJoCo 仿真与规划全栈（默认开启自动多候选与 CoM 约束）
ros2 launch gento_luna_bringup mujoco_simulation_bringup.launch.py enable_viewer:=true

# 终端 2：一键运行 3 方块连续抓取放置 Demo（方案 A）
./run_demo.sh

# 可选：运行自定义任务队列 YAML
./run_demo.sh --config /path/to/your_demo.yaml

# 可选：单物体固定位姿抓取放置（原命令完全兼容）
./run.sh
```
