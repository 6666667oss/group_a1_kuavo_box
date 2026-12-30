# CLAUDE.md — Kuavo 人形机器人视觉识别与搬运周转箱

本文件为接手本项目的工程入口指南。项目基于 **MuJoCo 3.2.7 + Python 3.10**，在扩建工业车间中实现乐聚 Kuavo S45 全真物理双足人形机器人的**纯视觉搜箱、三层货架抓取（含 500 Hz 真物理下蹲）、头部 Livox Mid-360 激光雷达建图避障（2D A\* + 25 Hz 硬可行 MPPI）与双工位搬运闭环**。

> **版本管理**：已绑定远端 `origin`（`6666667oss/group_a1_kuavo_box`），当前开发分支 `fix/high-tier-forearm-clearance`。`experiments/results/` 不入库，里面的内容删除后无法找回。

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
| **现役主线（默认）** | `--physics-mode freebase`<br>`configs/scene_freebase_config.yaml`<br>`configs/control_freebase_config.yaml`<br>`scene/factory_scene_freebase.xml`<br>`robots/kuavo/kuavo_s45_freebase.xml` | 6-DOF `<freejoint/>` + 28 路 500 Hz 纯力矩执行器 + 50 Hz ONNX AMP-RL 步行策略 (`robots/kuavo/policy_v45_amp.onnx`) + 500 Hz 下蹲控制器 + 三层共用的抓取流程 + 4 联 3 层货架 (`R-01`~`R-04`) + 红/蓝/绿三色箱 + 双工位 (`ST-01`/`ST-02`) + 头部 Livox Mid-360 激光雷达 + A\* + MPPI 避障 + 动态行人。 |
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
- **10 Hz**：头部倒装 Livox Mid-360 3D 激光雷达仿真扫描（`FactoryEnv.get_head_lidar_scan`）→ 静止障碍写入 `ObstacleMap` 格子地图、走动的人由 `LidarObstacleTracker` 单独跟踪 → `RouteKeeper` / `GlobalGridPlanner` 重规划。

### 车间关键几何参数（以 `configs/scene_freebase_config.yaml` 为准）
- **4 联三层货架（双向可达）**：`R-01` `(1.20, 0.0)`、`R-02` `(1.20, 1.20)`、`R-03` `(1.20, 2.40)`、`R-04` `(1.20, -1.20)`；三层台面高度：`low (L1) = 0.44 m`（需下蹲 `0.18 m`）、`mid (L2) = 0.82 m`、`high (L3) = 1.20 m`。
- **目标料箱（2×3 六料格注塑箱）**：外廓 `0.34 (L, +Y) × 0.24 (W, +X) × 0.18 (H, +Z) m`，`1.0 kg`，12 个结构碰撞体（`box_geoms`），支持 `red / blue / green` 随机配色。
- **双目标工位**：`ST-01` `(-1.60, -3.80, yaw=-pi/2)`、`ST-02` `(4.16, -3.80, yaw=-pi/2)`，两者关于传送带中点 x=1.28 对称，台面高 `0.80 m`，目标框 `0.46 × 0.36 m`。
- **随机障碍与行人**：2~4 个静态障碍（2 组堆叠纸箱/托盘 + 2 台静止轮式 AMR，定义在 `scene/factory_obstacles.xml`）+ `DynamicPedestrianController` 车间随机巡检行人（默认 `0.35 m/s`）。

---

## 4. 代码地图（重点大文件入口）

核心编排集中在 `experiments/runner.py`、`control/local_mppi_avoidance.py` 和 `scene/env.py`。行号会随改动漂移，以函数名为准：

| 文件 | 核心职责与关键入口 |
|---|---|
| `interfaces.py` | 共享数据契约：`BoxDetection`, `DualArmTargets`, `StandPose`, `BaseStatus`, `GraspFeedback`, `TrialRecord`。 |
| `scene/env.py` | `FactoryEnv`：`load`(L270), `reset`(L666, 货架/层高/颜色/起终点/障碍随机化), `step_freebase_control`(L1049, 500 Hz RL+下蹲+碰撞锁存), `get_camera`(L1332), `get_head_lidar_scan`(L1364), `get_robot_state`(L1459), `get_ground_truth_for_eval`(L1527)。 |
| `scene/dynamic_pedestrian.py` | `DynamicPedestrianController`：仅驱动仿真行人运动，严禁向机器人泄露真值。 |
| `scene/path_visualizer.py` | `draw_paths_to_mjv_scene`：3D 视口内 MPPI 扇面、A\* 路径与激光点绘制。 |
| `perception/box_detector.py` | `BoxDetector`（红/蓝/绿 HSV + 顶面/立面融合位姿估计）、`MultiFrameBoxFilter`、`compute_head_gaze_for_world_point`。 |
| `perception/multi_tier_search.py` | `MultiTierRackSearcher`（先在起点转头扫视全部货架，看到箱子就直接去那个货架；没看到再逐个走近看）、`infer_rack_and_tier_from_detection`（由视觉检出反推货架/接近侧/层高）。 |
| `perception/obstacle_map.py` | `ObstacleMap`：静止障碍格子地图。看不到的格子保持原样，不会因进入盲区而忘记。 |
| `perception/lidar_obstacle_tracker.py` | `LidarObstacleTracker`：滤除机身/地面/已知货架后聚类，并跟踪走动目标的速度。 |
| `perception/place_checker.py` | `PlaceChecker`：顶面点云 SVD 倾角 + 高度 + 四角入框核验。 |
| `planning/route_keeper.py` | `RouteKeeper`：行走路线的唯一入口。找不到路就原地等待并定时重试，不沿未校验的直线走。 |
| `planning/global_planner.py` | `GlobalGridPlanner`：2D 栅格 A\*。 |
| `planning/stand_planner.py` | `StandPlanner`：货架双侧与双工位站位。机身只跟随箱体转角的 35%（`stand_yaw_follow`）。 |
| `planning/grasp_points.py` | `GraspPointGenerator`：三层共用一套流程，差别只在 `tier_grasp_profiles` 的参数。 |
| `planning/state_machine.py` | `TaskState`（18 状态）与 `TaskStateMachine`（`formal_mode=True` 真值拦截、重试与超时）。 |
| `control/robot_outline.py` | 机器人外形的唯一定义（按姿态与高度分层的实测表），全局规划、局部避障和各阶段距离判断都从这里读取。 |
| `control/pregrasp_check.py` | `PreGraspChecker`：伸手前预演“伸手 → 合拢 → 抬箱”，全身离货架太近或够不到就调整站位、重新靠架。 |
| `control/amp_rl_controller.py` | `KuavoAmpRLController`：50 Hz ONNX 推理与 500 Hz 腿部 PD。 |
| `control/freebase_navigator.py` | `FreebaseNavigator`：空手/抬手/持箱三档速度闭环、超速急刹、斜率限幅；`set_target(straight_dir=±1)` 为直着进/退，走够距离就停。 |
| `control/squat_controller.py` | `FreebaseSquatController`：500 Hz 准静态下蹲/起身，各深度共用同一套平衡设置，可切回 AMP-RL。 |
| `control/local_mppi_avoidance.py` | `LocalMPPIAvoidance`（`compute_avoidance_cmd` L1301）与 `ArmSweepChecker`(L206)：25 Hz MPPI 避障与挥臂防碰。 |
| `control/dual_arm_ik.py` / `grasp_controller.py` / `trajectory.py` | 7-DOF 双臂 DLS-IK（含多余自由度回正与关节限位分担）、SE(3) 插值、双掌接触力校验与可选 `gated_weld`。 |
| `experiments/runner.py` | 端到端编排 `run_episode`(L293) → `_execute_episode_once`(L336)。内部按编号分段：1 头部与雷达(L818)、2 底盘导航(L953)、3 视觉与放置核验(L2017)、4 双臂参考轨迹(L2422)、5 接触反馈(L2650)、7 推进状态机(L2728)、9 回合后离线核验(L3074)。 |
| `experiments/run_single_demo.py` | 单次演示 CLI 入口（`--viewer` 实时窗口、录屏、全部随机车间参数）。 |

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

## 6. 当前开发进度与已知问题（2026-12-28）

### 当前进度
- **局部规划**：统一机器人外形、格子障碍地图、统一路线入口（`9a51ab7`）。
- **三层抓取**：起点扫视定位、直线靠架、抓前预演、抓取、离架三层共用一套流程（`e447c28`）。原 P0（`seed=13239` 上层掉箱）已修复，有专门的回归测试。
- **验证情况**：138 项测试全部通过。提交前的版本跑过 13 个未用过的随机场景（上层 4、中层 4、下层 5），全部完成。样本不大，**还没有固定考题下的成功率**。

### 走路模型的实测反应（改导航、避障、靠架前先看）
手臂**自然摆动**（`external_arm_q_14=None`，空手走路）和手臂**固定**（抬手、抱箱）是两种不同的反应。下表为开环实测，“模型输入”指乘完 `CMD_OBS_SCALES` 后送进网络的前向速度，单位 m/s：

| 模型输入 | -0.20 | -0.10 | -0.05 | 0 | 0.05 | 0.10 | 0.20 | 0.30 |
|---|---|---|---|---|---|---|---|---|
| 自然摆动，实际速度 | -0.32 | -0.19 | -0.11 | -0.04 | 0.02 | 0.07 | 0.28 | 0.41 |
| 手臂固定，实际速度 | -0.45 | -0.33 | -0.27 | -0.22 | -0.17 | -0.13 | 0.29 | 0.52 |

- 手臂固定时原地踏步会自己后退约 0.22 m/s；`FreebaseNavigator` 里空手/抬手/抱箱的 `_arm_bias` 不同（0 / 0.062 / 0.085）就是为此，**不要当成无用补偿删掉**。
- 手臂固定时慢速不连续，很难稳定走 0.2 m/s 以下。横移很弱（导航指令 0.22 实际约 0.06 m/s）。转向基本 1:1。起步约 1 s 后速度才稳定。
- **已试过且失败的改法**：在底层统一换算速度，并对所有情况把倾斜读数加 0.9°。空手时这个修正会抵消后退指令，机器人在架前原地踏步直到超时。8 个场景只完成 1 个（失败的 7 个里，确认是这个原因的有 2 个），已退回。若再做，应按“手臂是否固定”分成两套换算，单项测试也要两种都测。

### 待解决的问题
1. **[P1] 走路不准**：见上。到位时靠横移慢慢挪，耗时长，例如 `seed=16415` 返程末段。建议分两套换算，并多用转身加前进来代替横移。
2. **[P1] 返程过窄处卡住**：`seed=510 --shelf-level high`，箱子放好后回程站住不动，原因未查。
3. **[P1] 抱箱起步时手臂可能碰货架**：`seed=406`、`511`（`--shelf-level high`）在提交前的版本出现过，现版本未重测。
4. **[P2] 中层极端摆放会放弃抓取**：箱子靠边又斜向立柱时手伸不进去，预演不通过后主动停止，例如 `seed=509 --shelf-level mid`。
5. **[P2] 让行偏保守**：行人走开后仍会多等约 3 s。
6. **[P2] 批跑脚本滞后**：`run_batch_trials.py`、`run_boundary_stress.py` 默认仍走 `planar` 配置。缺一套固定的 `freebase` 考题（三层各约 20 个）来比较版本好坏。
7. **[P2] 结构遗留**：`runner.py` 的 `_execute_episode_once` 约 3,000 行，各阶段耦合；`scene/factory_decor.xml` 围墙为纯视觉（`contype=0`）。

### 修改原则
- 先把失败归类、找共同原因再统一改，不要按单个种子加规则。
- 不要放宽测试标准来通过测试。

---

## 7. 分层测试与常用演示命令

当前共 **138 个测试用例**。平时按修改范围定向运行；整块改完后并行跑全量（32 逻辑核、12 路并行约 2 分钟）：

```bash
PY=/home/xingwu/miniconda3/envs/kuavo_a1/bin/python
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY -m pytest --collect-only -q | grep "::" | xargs -d '\n' -P 12 -n 1 $PY -m pytest -q -p no:cacheprovider 2>&1 | grep -E "^FAILED|^ERROR|passed|failed" > experiments/results/tests.txt
grep -c "1 passed" experiments/results/tests.txt   # 应为 138
grep -v "1 passed" experiments/results/tests.txt   # 应为空；有内容就是没过的项
```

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

# 3. 三层货架抓取、起点扫视、抓前预演与 500 Hz 下蹲（26 tests）
$PY -m pytest -q tests/test_three_tier_grasp.py

# 3b. 离货架距离、障碍记忆与路线约定（15 + 14 tests）
$PY -m pytest -q tests/test_rack_clearance.py tests/test_route_contract.py

# 4. 真实扩展车间多障碍/双向取放/动态行人闭环（6 tests）
$PY -m pytest -q tests/test_workshop_optimization.py

# 5. planar 兼容基线 E2E（2 tests）
$PY -m pytest -q tests/test_full_e2e.py
```

### 常用单次演示命令
不写 `--output-dir` 时结果存进 `experiments/results/single_demo`，会覆盖里面保存的 `seed=13239` 旧失败记录，请始终指定输出目录：

```bash
PY=/home/xingwu/miniconda3/envs/kuavo_a1/bin/python

# 完全随机车间 + 3D 窗口（R 重开，Space/P 暂停；终端开头会打印 seed）
$PY -m experiments.run_single_demo --viewer --output-dir experiments/results/view

# 固定基准位（R-01 中层蓝箱、无随机障碍、无行人）+ 录屏
$PY -m experiments.run_single_demo --fixed-baseline --record-video --output-dir experiments/results/freebase_fixed

# 三层各一个能完成的随机场景
$PY -m experiments.run_single_demo --viewer --seed 621 --shelf-level low --output-dir experiments/results/view
$PY -m experiments.run_single_demo --viewer --seed 614 --shelf-level mid --output-dir experiments/results/view
$PY -m experiments.run_single_demo --viewer --seed 513 --shelf-level high --output-dir experiments/results/view

# 指定货架 / 层高 / 颜色 / 工位 / 障碍数
$PY -m experiments.run_single_demo --seed 42 --rack-id R-02 --shelf-level low --box-color green --goal-id ST-02 --obstacles 3 --no-pedestrian --viewer --output-dir experiments/results/view
```
