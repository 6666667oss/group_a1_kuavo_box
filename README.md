# Kuavo 人形机器人视觉识别与搬运周转箱

基于 **MuJoCo 3.2.7 + Python 3.10** 的全真物理双足人形机器人（乐聚 Kuavo S45）工业车间自主搬运仿真工程。支持在 4 联三层货架与双工位扩展车间中，完成**纯相机视觉搜箱与三层位姿估计、500 Hz 真物理双足下蹲与双臂纯物理抱取、头部 Livox Mid-360 激光雷达建图跟踪、2D 栅格 A\* 全局路由 + 25 Hz 硬可行 MPPI 动静态避障**，以及放置视觉核验与空手返程闭环。

**[A1 组交付说明与答辩演示](DELIVERY.md)**　原命令与 MuJoCo 界面保持不变。用 `python -m experiments.run_single_demo --fixed-baseline --viewer --mission configs/brain_dispatch.yaml` 演示持箱半程改派。追加 `--dashboard` 才会打开独立决策台。箱沿实测、双臂自适应、指垫测力与多箱选色均可按需使用，见[组内取舍与复现说明](docs/decision.md)。

> 供 AI 编程助手快速接手的架构地图、代码入口与分层测试说明详见 [CLAUDE.md](CLAUDE.md)。

---

## 1. 核心能力概览

- **全真物理自由浮动双足（`freebase`，默认模式）**：基于 Kuavo `biped_s45` 6-DOF `<freejoint/>`、28 路 500 Hz 纯力矩执行器、26 个鞋底真实地面碰撞体与 10 处全身连杆碰撞体，集成官方 50 Hz ONNX AMP-RL 步行策略（`robots/kuavo/policy_v45_amp.onnx`）与 `FreebaseNavigator` 三档速度闭环控制；同时保留 `planar` 兼容基线（12-DOF 解析腿部 IK + 3-DOF 平面平衡引导）。
- **4 联 × 3 层货架双向取放与真物理下蹲**：支持 `R-01`~`R-04` 四个三层货架（下层 `L1=0.44 m` / 中层 `L2=0.82 m` / 上层 `L3=1.20 m`）西/东双向接近；下层抓取通过 `FreebaseSquatController`（500 Hz 矢状面 IK + 足底支反力前馈 + CoM 闭环）完成平滑深蹲、抱箱、起身并无扰切回 AMP-RL 步行。三层共用同一套靠架、抓取和离架流程；伸手前先预演整个动作（`PreGraspChecker`），离货架太近或够不到就调整站位。
- **零真值泄漏的多色多面视觉感知**：支持 `red / blue / green` 三色 2×3 六料格注塑箱（12 个结构碰撞体），通过 `BoxDetector` 顶面+立面融合定位、`MultiFrameBoxFilter` 多帧离群剔除及 `MultiTierRackSearcher` 主动搜箱（先在起点扫视全部货架，看到后直接前往；没看到再逐个走近），纯视觉反推目标货架、接近侧与层高；落台后由 `PlaceChecker` 执行顶面点云 SVD 倾角与四角入框核验。
- **头部激光雷达感知与动静态避障**：头部倒装 Livox Mid-360 3D 激光雷达（10 Hz）驱动 `ObstacleMap` 静止障碍格子地图与 `LidarObstacleTracker` 动态目标跟踪，结合 `RouteKeeper` + `GlobalGridPlanner`（2D 栅格 A\* 实时重规划）、`LocalMPPIAvoidance`（25 Hz 硬可行 MPPI + 100 Hz 安全监控 + `ArmSweepChecker`）与 500 Hz 障碍碰撞锁存，在随机静态障碍（堆叠箱/静止 AMR）与车间随机路径动态行人环境下完成避障转运。
- **纯物理双臂抓持**：双臂 7-DOF DLS-IK（`mujoco.mj_jacSite`）+ 五次多项式 SE(3) 插值 + 9 块仿生指掌刚体碰撞体 + 局部高静摩擦接触对，默认无任何吸附约束（`assistance_mode: "none"`），同时保留可选门控 `gated_weld` 验证模式。

---

## 2. 仓库目录结构

```text
group_a1_kuavo_box/
├── CLAUDE.md                        # 架构地图、大文件入口导航与分层测试说明
├── interfaces.py                    # 共享数据结构与坐标系契约
├── configs/
│   ├── scene_freebase_config.yaml   # [默认 freebase] 4 货架×3 层、双工位、激光雷达与障碍配置
│   ├── control_freebase_config.yaml # [默认 freebase] 三层抓姿、500 Hz 力矩、导航与 MPPI 参数
│   ├── scene_config.yaml            # [planar 兼容] 场景与相机参数
│   ├── control_config.yaml          # [planar 兼容] 规划、IK 与状态机参数
│   ├── dev_seeds.yaml               # 开发与边界测试种子集
│   └── eval_seeds.yaml              # 独立扰动试验种子配置
├── robots/
│   ├── kuavo/                       # Kuavo biped_s45 STL/MJCF（freebase & planar）与 ONNX 策略
│   └── MODEL_SOURCES.md             # 模型/权重来源、许可证与修改记录
├── scene/
│   ├── factory_scene_freebase.xml   # 默认全真物理扩建车间主场景
│   ├── factory_scene.xml            # planar 兼容基线场景
│   ├── factory_decor.xml            # 纯视觉厂房/输送线/货架外观装饰（contype=0）
│   ├── factory_obstacles.xml        # 静态障碍物库（堆叠箱 + 轮式 AMR）与动态行人模型
│   ├── env.py                       # MuJoCo 仿真环境封装（500 Hz 物理/碰撞锁存/相机/激光雷达）
│   ├── dynamic_pedestrian.py        # 车间随机路径动态巡检行人控制器
│   ├── path_visualizer.py           # MuJoCo 3D 视口 MPPI 19-arc 扇面与路径可视化
│   └── assets/                      # 自生成纹理与 generate_assets.py
├── perception/
│   ├── camera_utils.py              # 相机内参、深度反投影与 MuJoCo <-> OpenCV 坐标转换
│   ├── obstacle_map.py              # 静止障碍格子地图（盲区内不遗忘）
│   ├── box_detector.py              # 多色三层周转箱顶面+立面融合检测与多帧滤波
│   ├── multi_tier_search.py         # 起点扫视 + 逐架搜箱，纯视觉反推货架与层高
│   ├── lidar_obstacle_tracker.py    # 头部 Livox Mid-360 点云聚类与走动目标跟踪
│   └── place_checker.py             # 工作台放置区域 SVD 倾角与入框核验
├── planning/
│   ├── route_keeper.py              # 行走路线统一入口（没有路时等待并重试）
│   ├── global_planner.py            # 2D 栅格 A* 全局路径规划器（支持雷达实时重规划）
│   ├── stand_planner.py             # 货架双侧与双工位站位规划、可达性筛查
│   ├── grasp_points.py              # 分层抓点与阶段目标 SE(3) 位姿生成
│   └── state_machine.py             # 18 状态任务有限状态机（含 formal_mode 真值门禁）
├── control/
│   ├── robot_outline.py             # 机器人外形的唯一定义（规划与避障共用）
│   ├── pregrasp_check.py            # 伸手前预演，检查全身与货架间隙
│   ├── amp_rl_controller.py         # 乐聚 kuavo_v45 50 Hz ONNX AMP-RL 策略与 500 Hz 腿部 PD
│   ├── freebase_navigator.py        # 自由浮动双足三档速度闭环、阻尼与刹车滞回导航器
│   ├── squat_controller.py          # 500 Hz 准静态下蹲/起身平衡控制器
│   ├── local_mppi_avoidance.py      # 25 Hz 硬可行局部 MPPI 避障与挥臂防碰守卫
│   ├── dual_arm_ik.py               # 基于 mujoco.mj_jacSite 的 7-DOF 双臂 DLS-IK
│   ├── grasp_controller.py          # 双臂夹持、持箱基座随动、接触力校验与门控辅助
│   ├── trajectory.py                # SE(3) 五次/余弦平滑轨迹插值
│   ├── base_controller.py           # [planar 兼容] 非阻塞 3-DOF 平面底座移动控制器
│   └── gait_controller.py           # [planar 兼容] 12-DOF 下肢解析 IK 双足步态控制器
├── experiments/
│   ├── runner.py                    # 全链路闭环仿真执行器与离线 5 阶段严核
│   ├── run_single_demo.py           # 单次完整任务演示与 3D 交互窗口入口
│   ├── run_batch_trials.py          # 自动化随机批跑与逐回合落盘入口
│   ├── run_boundary_stress.py       # 极限边界工况压测与 gated_weld 对照脚本
│   ├── analyze_results.py           # 批跑汇总统计与控制曲线绘制
│   ├── eval_scene_vision.py         # 多扰动位姿视觉回归评估
│   ├── analyze_yhand.py             # 灵巧手对照表统计脚本
│   └── results/                     # 运行输出（轨迹 CSV、日志、帧叠图、录屏）
├── docs/
│   ├── scene_beautify_report.md     # 2×3 料格箱与早期场景美化回归报告
│   └── figures/                     # 诊断曲线与视觉叠加图
├── tests/                           # 共 211 项测试，含原 138 项和 73 项调度与抓取增强测试
├── requirements.txt                 # 锁定依赖版本
└── README.md
```

---

## 3. 环境安装与运行命令

### 环境准备
```bash
conda create -n kuavo_a1 python=3.10 -y
conda activate kuavo_a1
pip install -r requirements.txt
```

### 运行演示（`experiments.run_single_demo`）
```bash
# 1. [默认] 全随机扩展车间（随机货架/三层/三色/起终点/2~4静态障碍 + 动态行人）+ 3D 交互窗口
#    窗口热键：R / Backspace 重新开始，Space / P 暂停/继续；终端开头会打印 seed，加 --seed 可重看
python -m experiments.run_single_demo --viewer --output-dir experiments/results/view

# 2. 固定基准位（R-01 中层蓝箱、零扰动、无随机障碍、无行人）+ 录屏
python -m experiments.run_single_demo --fixed-baseline --record-video --output-dir experiments/results/freebase_demo

# 3. 指定货架 / 层高 / 颜色 / 起终点 / 障碍数 / 关闭动态行人
python -m experiments.run_single_demo \
  --seed 42 --rack-id R-02 --shelf-level low --box-color green \
  --start-id S-01 --goal-id ST-02 --obstacles 3 --no-pedestrian --viewer \
  --output-dir experiments/results/view

# 4. 指定极限箱体位姿偏移（与 --fixed-baseline 互斥）
python -m experiments.run_single_demo --dx 0.015 --dy 0.11 --dyaw 20 --output-dir experiments/results/corner_demo

# 5. 保留 planar 兼容基线演示
python -m experiments.run_single_demo --fixed-baseline --physics-mode planar --record-video --output-dir experiments/results/fixed_demo
```

> 不写 `--output-dir` 时，原演示、任务调度和独立决策台分别写入 `experiments/results/` 下的 `single_demo/`、`decision_demo/`、`decision_dashboard/`。同目录重跑会覆盖同名文件。

主要 CLI 参数一览（完整列表见 `python -m experiments.run_single_demo --help`）：
- `--physics-mode {freebase,planar}`：物理仿真模式（默认 `freebase`）。
- `--seed INT` / `--fixed-baseline`：复现指定种子或切回零扰动固定基准。
- `--rack-id {R-01..R-04}` / `--shelf-level {low,mid,high}` / `--box-color {red,blue,green}`：指定目标料箱位置、层高与颜色。
- `--start-id {S-01..S-04}` / `--goal-id {ST-01,ST-02}`：指定起始待机位与目标工位。
- `--obstacles INT` / `--no-pedestrian` / `--pedestrian-speed FLOAT` / `--avoidance {none,static,dynamic}`：配置静态障碍物数量、动态行人及走廊演示柱模式。
- `--viewer` / `--speed FLOAT` / `--hold-end FLOAT` / `--record-video` / `--output-dir PATH`：可视化、录屏与输出目录控制。

### 批量试验、边界压测与视觉评估
批跑与边界压测目前默认使用 `planar` 兼容配置，不代表三层车间主线的表现。

```bash
# 开发扰动集批跑与分析出图
python -m experiments.run_batch_trials --seeds configs/dev_seeds.yaml --output experiments/results/dev_trials.csv --evidence-root experiments/results/dev_trials_evidence --overwrite
python -m experiments.analyze_results --input experiments/results/dev_trials.csv --out-dir experiments/results/dev_report

# 确定性极限边界压测（9 项纯物理 + 1 项 gated_weld）
python -m experiments.run_boundary_stress --output-dir experiments/results/boundary_stress

# 多扰动位姿视觉回归评估（WSL/Linux 离屏渲染可按需加 MUJOCO_GL=glfw）
python -m experiments.eval_scene_vision --output-dir experiments/results/scene_vision_eval
```

### 运行测试（本分支共 211 项）
```bash
# 快速核心契约与模块单元测试
python -m pytest -q tests/test_contracts.py tests/test_planning_m3.py tests/test_scene_m1.py tests/test_perception_m2.py tests/test_control_m4.py

# 三层货架抓取、起点扫视、抓前预演与 500 Hz 下蹲专项测试（26 tests）
python -m pytest -q tests/test_three_tier_grasp.py

# 离货架距离、障碍记忆与路线约定（15 + 14 tests）
python -m pytest -q tests/test_rack_clearance.py tests/test_route_contract.py

# 扩展车间多障碍、双向取放与动态行人专项测试（6 tests）
python -m pytest -q tests/test_workshop_optimization.py

# 局部 MPPI 避障与自由浮动双足物理测试（24 + 18 tests）
python -m pytest -q tests/test_local_avoidance.py tests/test_freebase_physics.py

# 全量回归测试（含多个长耗时 E2E 仿真；并行跑法见 CLAUDE.md 第 7 节）
python -m pytest -v
```

---

## 4. 当前开发进度与已知问题（2026-12-28）

### 已完成
- **运动控制与避障**：500 Hz 障碍碰撞锁存、100 Hz 速度闭环、25 Hz MPPI 避障与挥臂防碰；规划和避障共用同一份机器人外形，静止障碍用格子地图记录，找不到路时原地等待并重试。
- **扩建车间场景**：4 联三层货架双侧取放、三色料箱、双工位、连续随机起终点、2~4 个静态障碍、动态行人。
- **三层抓取**：起点扫视定位、直线靠架、抓前预演、抓取、离架三层共用一套流程。之前的上层掉箱问题（`seed=13239`）已修复并加入回归测试。
- **验证情况**：138 项测试全部通过；提交前的版本在 13 个未用过的随机场景（上层 4、中层 4、下层 5）中全部完成。样本不大，还不能当作正式成功率。

### 已知问题
1. **[P1] 走路不准**：实际前后速度与指令有偏差，横移很弱，到位时要慢慢挪。原因已查清（手臂自然摆动和固定时，走路模型的反应不同），实测数据与改法建议见 [CLAUDE.md](CLAUDE.md) 第 6 节。
2. **[P1] 返程过窄处可能卡住**：箱子已放好，回程站住不动。复现：`--seed 510 --shelf-level high`。
3. **[P1] 抱箱起步时手臂可能碰货架**：`--seed 406`、`--seed 511`（`--shelf-level high`）出现过，现版本未重测。
4. **[P2] 中层极端摆放会放弃抓取**：箱子靠边又斜向立柱时手伸不进去，会主动停止。例：`--seed 509 --shelf-level mid`。
5. **[P2] 让行偏保守**：行人走开后仍会多等约 3 s。
6. **[P2] 缺少固定考题**：`run_batch_trials.py`、`run_boundary_stress.py` 默认仍用 `planar` 配置，还没有三层车间的批量成功率。
7. **[P2] 结构遗留**：`experiments/runner.py` 的 `_execute_episode_once` 约 3,000 行，建议按阶段拆分；厂房围墙和输送线为纯视觉（`contype=0`）；`configs/eval_seeds.yaml` 默认 `locked: false`，演练需加 `--allow-unlocked`。

---

## 5. 核心工程契约与复位说明

- **严格数据隔离**：正式模式（`formal_mode=True`, `debug_gt=False`）严禁感知、规划、避障与控制器读取任何箱体或行人真值；`FactoryEnv.get_ground_truth_for_eval()` 仅用于回合结束后的离线误差与成败核验。
- **坐标系约定**：统一使用米（`m`）与弧度（`rad`）；箱体局部系 `+X` 短边前向（`0.24 m`）、`+Y` 长边左向（`0.34 m`）、`+Z` 向上（`0.18 m`）；左右手 `ee_left / ee_right` 掌心法向分别为 `-Y_ee / +Y_ee`；MuJoCo 相机系与 OpenCV 光学系转换矩阵为 `diag(1, -1, -1)`。
- **环境复位**：每次试验前必须调用 `FactoryEnv.reset(...)` 执行 `mj_resetData`、关节与控制器积分清零、辅助约束解除及碰撞统计清零，待箱体静置稳定后开始任务。
- **第三方模型与许可证**：Kuavo `biped_s45` 模型与 `policy_v45_amp.onnx` 来源及修改记录见 [robots/MODEL_SOURCES.md](robots/MODEL_SOURCES.md)（MIT License）。
