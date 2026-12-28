# CLAUDE.md — Kuavo 人形机器人视觉识别与搬运周转箱

本文件为接手本项目的工程入口指南。项目基于 **MuJoCo 3.2.7 + Python 3.10**，在扩建工业车间中实现乐聚 Kuavo S45 全真物理双足人形机器人的**纯视觉搜箱、三层货架抓取（含 500 Hz 真物理下蹲）、头部 Livox Mid-360 激光雷达建图避障（2D A\* + 25 Hz 硬可行 MPPI）与双工位搬运闭环**。

> **重要说明**：当前目录无 `.git` 历史（`experiments/runner.py` 内 `get_git_commit_short()` 会自动降级返回 `"unknown"`，不影响运行与测试）。

---

## 1. 运行环境与渲染命令

**切勿直接使用系统默认 `python`（指向 `miniconda3/base`，缺少依赖）**，必须使用 `kuavo_a1` 环境：

```bash
PY=/home/xingwu/miniconda3/envs/kuavo_a1/bin/python
```

- 核心锁定依赖：`Python 3.10`、`mujoco==3.2.7`、`numpy==1.26.4`、`opencv-python==4.10.0.84`、`PyYAML==6.0.2`、`matplotlib==3.9.2`、`pytest==8.3.4`、`onnxruntime==1.23.2`（见 `requirements.txt`）。
- 离屏相机渲染或 WSL/Linux 窗口渲染如需指定后端，使用 `MUJOCO_GL=glfw`（或无头环境 `MUJOCO_GL=egl` / `osmesa`）。

---

## 2. 现役主线 vs 历史兼容代码

开发与调优默认面向 **现役 `freebase` 全真物理主线**；改动时勿破坏 `planar` 兼容单测：

| 类别 | 对应文件 / 模式 | 说明 |
|---|---|---|
| **现役主线（默认）** | `--physics-mode freebase`<br>`configs/scene_freebase_config.yaml`<br>`configs/control_freebase_config.yaml`<br>`scene/factory_scene_freebase.xml`<br>`robots/kuavo/kuavo_s45_freebase.xml` | 6-DOF `<freejoint/>` + 28 路 500 Hz 纯力矩执行器 + 50 Hz ONNX AMP-RL 步行策略 (`robots/kuavo/policy_v45_amp.onnx`) + 500 Hz 下蹲控制器 + 4 联 3 层货架 (`R-01`~`R-04`) + 红/蓝/绿三色箱 + 双工位 (`ST-01`/`ST-02`) + 头部 Livox Mid-360 激光雷达 + A\* + MPPI 避障 + 动态行人。 |
| **历史兼容基线** | `--physics-mode planar`<br>`configs/scene_config.yaml`<br>`configs/control_config.yaml`<br>`scene/factory_scene.xml`<br>`robots/kuavo/kuavo_s45_planar.xml`<br>`control/base_controller.py`, `control/gait_controller.py` | 3-DOF 平面防倾倒引导 + 12-DOF 解析腿部 IK 步态；由旧单测及 `run_batch_trials.py` / `run_boundary_stress.py` 默认使用。 |
| **保留桩数据** | `yhand_exp/yhand_trials.csv`<br>`experiments/analyze_yhand.py` | 与仿真零耦合，仅保留空表头以保证 `tests/test_m5_experiments.py` 通过，无需主动修改。 |
| **旧阶段文档** | `docs/scene_beautify_report.md` | 仅记录早期单货架 2×3 料格箱与装饰件美化基线；最新车间布局以 `configs/scene_freebase_config.yaml` 与 `scene/factory_scene_freebase.xml` 为准。 |

---

## 3. 多频率控制闭环与车间场景规格

### 控制频率分层
- **500 Hz (`dt = 0.002 s`)**：MuJoCo 物理步进、全身力矩 PD + `qfrc_bias` 双臂重力前馈（`scene/env.py`）、`FreebaseSquatController` 下蹲/起身平衡（`control/squat_controller.py`）、车间/走廊障碍碰撞锁存（500 Hz 逐子步记录，防 100 Hz 采样漏碰）。
- **100 Hz (`dt = 0.01 s`, `n_substeps=5`)**：`run_episode` 主循环、18 状态 `TaskStateMachine`、`FreebaseNavigator` 三档速度闭环与刹稳门禁、100 Hz 安全距离监控与 `ArmSweepChecker`。
- **50 Hz**：官方 `KuavoAmpRLController` ONNX 推理（`robots/kuavo/policy_v45_amp.onnx`，输入 `(1, 88)`，输出 `(1, 26)`，`arm_obs_isolation: true`）。
- **25 Hz (`eval_interval_ticks=4`)**：`LocalMPPIAvoidance` 硬可行局部避障采样与 19-arc 路径规划。
- **10 Hz**：头部倒装 Livox Mid-360 3D 激光雷达仿真扫描（`FactoryEnv.get_head_lidar_scan`）→ `LidarObstacleTracker` 聚类与速度估计 → `GlobalGridPlanner` 实时重规划。

### 车间关键几何参数（以 `configs/scene_freebase_config.yaml` 为准）
- **4 联三层货架（双向可达）**：`R-01` `(1.20, 0.0)`、`R-02` `(1.20, 1.20)`、`R-03` `(1.20, 2.40)`、`R-04` `(1.20, -1.20)`；三层台面高度：`low (L1) = 0.44 m`（需下蹲 `~0.165 m`）、`mid (L2) = 0.82 m`、`high (L3) = 1.20 m`。
- **目标料箱（2×3 六料格注塑箱）**：外廓 `0.34 (L, +Y) × 0.24 (W, +X) × 0.18 (H, +Z) m`，`1.0 kg`，12 个结构碰撞体（`box_geoms`），支持 `red / blue / green` 随机配色。
- **双目标工位**：`ST-01` `(-1.60, -3.80, yaw=-pi/2)`、`ST-02` `(4.15, 0.20, yaw=0.0)`，台面高 `0.80 m`，目标框 `0.46 × 0.36 m`。
- **随机障碍与行人**：2~4 个静态障碍（2 组堆叠纸箱/托盘 + 2 台静止轮式 AMR，定义在 `scene/factory_obstacles.xml`）+ `DynamicPedestrianController` 车间随机巡检行人（默认 `0.35 m/s`）。

---

## 4. 代码地图（重点大文件入口）

全项目约 1.9 万行 Python，核心编排集中在 `experiments/runner.py`、`control/local_mppi_avoidance.py` 和 `scene/env.py`：

| 文件 | 行数 | 核心职责与关键入口 |
|---|---:|---|
| `interfaces.py` | 111 | 共享数据契约：`BoxDetection`, `DualArmTargets`, `StandPose`, `BaseStatus`, `GraspFeedback`, `TrialRecord`。 |
| `scene/env.py` | 1,503 | `FactoryEnv`：`load`(L265), `reset`(L661, 支持货架/层高/颜色/起终点/障碍随机化), `step_freebase_control`(L1043, 500 Hz RL+下蹲+碰撞锁存), `get_camera`(L1289), `get_head_lidar_scan`(L1321), `get_robot_state`(L1416), `get_ground_truth_for_eval`(L1484)。 |
| `scene/dynamic_pedestrian.py` | 264 | `DynamicPedestrianController`：仅驱动仿真 mocap 行人运动，严禁向机器人泄露真值。 |
| `scene/path_visualizer.py` | 403 | `draw_paths_to_mjv_scene`：MuJoCo 3D 视口内 19-arc MPPI 扇面、A\* 路径与激光点绘制。 |
| `perception/box_detector.py` | 517 | `BoxDetector`（红/蓝/绿 HSV + 顶面/立面融合 3D 位姿估计）、`MultiFrameBoxFilter`、`compute_head_gaze_for_world_point`。 |
| `perception/multi_tier_search.py` | 255 | `MultiTierRackSearcher`（就近巡检 4 货架 × 3 层头部扫描）、`infer_rack_and_tier_from_detection`（纯视觉反推货架/接近侧/层高）、`get_recheck_dist_for_level`。 |
| `perception/lidar_obstacle_tracker.py` | 418 | `LidarObstacleTracker`：头部 3D 点云滤除机身/地面/已知货架后做 DBSCAN 聚类与多帧速度跟踪。 |
| `perception/place_checker.py` | 224 | `PlaceChecker`：基于相机顶面点云 SVD 拟合倾角 + 高度 + 四角入框核验。 |
| `planning/global_planner.py` | 329 | `GlobalGridPlanner`：2D 栅格 A\* 全局路由，支持接入激光雷达动态重规划。 |
| `planning/stand_planner.py` | 251 | `StandPlanner`：货架双侧与双工位站位筛选、`check_box_in_target_zone`。 |
| `planning/grasp_points.py` | 365 | `GraspPointGenerator`：按 `tier_grasp_profiles`（`low/mid/high` 不同俯仰/内收/预抱参数）生成左右手 SE(3) 抓点。 |
| `planning/state_machine.py` | 682 | `TaskState`（18 状态）与 `TaskStateMachine`（含 `formal_mode=True` 真值拦截门禁、重试与超时控制）。 |
| `control/amp_rl_controller.py` | 207 | `KuavoAmpRLController`：对齐乐聚官方 `AmpWalkController.cpp` 的 50 Hz ONNX 推理与 500 Hz 腿部 PD。 |
| `control/freebase_navigator.py` | 866 | `FreebaseNavigator`：空手/持箱/倒退三档速度闭环、超速阻尼、刹车滞回与斜率限幅。 |
| `control/squat_controller.py` | 203 | `FreebaseSquatController`：下层货架 L1 抓取专用 500 Hz 准静态深蹲/起身控制（矢状面 IK + 足底反力前馈 + CoM 闭环），支持无扰切回 AMP-RL。 |
| `control/local_mppi_avoidance.py` | 2,040 | `LocalMPPIAvoidance`（`compute_avoidance_cmd` L1353）与 `ArmSweepChecker`(L203)：移植自 RoboCup `opl_dynamic_avoidance` 的硬可行 MPPI 避障与挥臂扫掠防碰守卫。 |
| `control/dual_arm_ik.py` / `grasp_controller.py` / `trajectory.py` | 267 / 327 / 176 | 基于 `mujoco.mj_jacSite` 的 7-DOF 双臂 DLS-IK、五次/余弦 SE(3) 插值、双掌接触力校验（`mj_contactForce`）与可选 `gated_weld`。 |
| `experiments/runner.py` | 3,669 | 端到端闭环总编排 `run_episode`(L276)：内部 `_execute_episode_once`(L319) 串联感知巡检(L740, L2224)、A\*/MPPI 导航(L879~L2185)、三层分相抓抬/下蹲/撤臂(L2584~L2905)、状态切换与离线 5 阶段严核(L2949~L3669)。 |
| `experiments/run_single_demo.py` | 168 | 单次演示 CLI 入口（支持 `--viewer` 实时交互、录屏、全部随机车间参数）。 |

---

## 5. 不可违反的核心工程红线

1. **严禁真值泄漏（Zero GT Leakage）**：
   - 正式路径（`debug_gt=False` / `formal_mode=True`）下，感知、巡检、规划与避障**严禁**读取 `env.get_ground_truth_for_eval()`、箱体所在货架 ID/层高或动态行人真值坐标。
   - 货架与层高只能由 `infer_rack_and_tier_from_detection()` 从相机 3D 检出反推；静态与动态障碍只能由 `LidarObstacleTracker` 从头部激光雷达扫描获取。
   - `get_ground_truth_for_eval()` 仅允许用于回合结束后离线误差/掉箱/入框核验。
2. **默认纯物理抓取（无吸附作弊）**：
   - 默认 `assistance_mode: "none"`，`box_grasp_weld` 必须保持 `active=0`，靠 9 块仿生手部碰撞体 + 手箱局部 `<pair>` 摩擦与双臂夹持力完成抓运。`gated_weld` 仅作可选显式验证模式。
3. **坐标系铁律**：
   - 全局长度用米 (`m`)、内部角度用弧度 (`rad`)，齐次矩阵 `T_A_B` 表示 `p_A = T_A_B @ p_B`。
   - 箱体局部系：`+X` 短边前向 (`0.24 m`)，`+Y` 长边左向 (`0.34 m`)，`+Z` 竖直向上 (`0.18 m`)。
   - 末端 Site：`+X_ee` 指尖朝前，`+Z_ee` 向上，`ee_left` 掌心法向 `-Y_ee`，`ee_right` 掌心法向 `+Y_ee`。
   - 相机系对齐：MuJoCo `(+X 右, +Y 上, -Z 前)` ↔ OpenCV `(+X 右, +Y 下, +Z 前)`，转换矩阵 `diag(1, -1, -1)`。
4. **控制与物理安全**：
   - `freebase` 模式下禁止引入人为外力/轨道约束；所有碰撞检查以 500 Hz 锁存结果为准（`env.has_any_obstacle_collision()`）。

---

## 6. 当前开发进度与已知问题（交接状态）

### 当前进度
- **已收口**：Stage 1–4 运动控制与硬可行 MPPI 避障、头部 Livox Mid-360 激光雷达跟踪 + 2D A\* 实时重规划、4 联 3 层双向货架 + 双工位 + 静态障碍 + 动态行人车间扩展。
- **最新开发中（三层货架抓取主线）**：`control/squat_controller.py`、`perception/multi_tier_search.py`、多面三色 `BoxDetector` 及 `runner.py` 中的 `low/mid/high` 分层抓取与离架流程已跑通固定基准与 `R-02` 跨货架绿箱巡检（`tests/test_three_tier_grasp.py` 8/8 通过），**正在向全随机多障碍/大偏置泛化稳定收口**。

### 待优先解决的问题
1. **[P0] `high` 层随机偏置抓取在 `CLEAR_RACK` 掉箱（已留存复现证据）**
   - 复现：`seed=13239`（见 `experiments/results/single_demo/events.json` 与 `trajectory.csv`），`R-01` `high` 层红箱（`dy=-0.065 m, dyaw=+9.8°`）+ 3 障碍 + 动态行人。
   - 根因线索：`GRASP_CLOSE`/`LIFT_BOX` 期间机身 `base_yaw` 由 `+0.08 rad` 漂移至 `-0.22 rad`，导致 `CLEAR_RACK`（`pull_in` → `walk_back` → `lower_tuck`，`runner.py` L2601–L2646）中左臂 IK 误差发散（`63 mm → 212 mm → 493 mm`），最终在 `t=42.8 s` 丢箱触发 `FAIL_SAFE`。
   - 同时需对 `low/mid/high` 三层在随机位姿偏移 + 多障碍 + 动态行人组合下做多 seed 批量泛化验证。
2. **[P1] 跨货架主动巡检耗时偏长**：`seed=13239` 中 `PERCEIVE_BOX` 耗时 `26.91 s`（巡检叠加动态行人 `contact_stop_ticks=847`）。
3. **[P1] 批跑脚本滞后**：`experiments/run_batch_trials.py`、`experiments/run_boundary_stress.py` 默认仍走 `planar` 配置，尚未适配 `freebase` 三层车间批跑。
4. **[P2] 结构遗留**：`runner.py` 的 `run_episode` 单函数 3,393 行高度耦合；`scene/factory_decor.xml` 围墙为纯视觉（`contype=0`）。

---

## 7. 分层测试与常用演示命令

当前共 **91 个测试用例**。全量包含多个长耗时自由浮动双足 E2E 仿真，**请按修改范围定向运行测试**，最后再跑相关 E2E 回归：

### 快速单元测试（数秒内完成）
```bash
PY=/home/xingwu/miniconda3/envs/kuavo_a1/bin/python

# 契约与纯算法状态机/规划/统计（最快，无重型仿真）
$PY -m pytest -q tests/test_contracts.py tests/test_planning_m3.py tests/test_gait_control.py tests/test_m5_experiments.py

# 场景、视觉感知与双臂 IK/抓取单元
$PY -m pytest -q tests/test_scene_m1.py tests/test_perception_m2.py tests/test_control_m4.py tests/test_m3_m4_integration.py tests/test_scene_beautify.py
```

### 专项模块与 E2E 回归（单条 freebase E2E 约 20–60 秒）
```bash
# 1. 自由浮动双足底层物理、步态与碰撞（18 tests）
$PY -m pytest -q tests/test_freebase_physics.py

# 2. 局部 MPPI 避障与头部激光雷达（24 tests）
$PY -m pytest -q tests/test_local_avoidance.py

# 3. 三层货架抓取、多面视觉定位、500 Hz 下蹲与跨货架巡检（8 tests）
$PY -m pytest -q tests/test_three_tier_grasp.py

# 4. 真实扩展车间多障碍/双向取放/动态行人闭环（6 tests）
$PY -m pytest -q tests/test_workshop_optimization.py

# 5. planar 兼容基线 E2E（2 tests）
$PY -m pytest -q tests/test_full_e2e.py
```

### 常用单次演示命令
```bash
PY=/home/xingwu/miniconda3/envs/kuavo_a1/bin/python

# 默认全随机车间（随机货架/三层/三色/起终点/静态障碍 + 动态行人）+ 3D 交互窗口（R 重开，Space/P 暂停）
$PY -m experiments.run_single_demo --viewer

# 固定基准位（R-01 中层蓝箱、无随机障碍、无行人）+ 录屏
$PY -m experiments.run_single_demo --fixed-baseline --record-video --output-dir experiments/results/freebase_fixed

# 指定货架 / 层高 / 颜色 / 工位 / 障碍数复现
$PY -m experiments.run_single_demo --seed 42 --rack-id R-02 --shelf-level low --box-color green --goal-id ST-02 --obstacles 3 --no-pedestrian --viewer
```
