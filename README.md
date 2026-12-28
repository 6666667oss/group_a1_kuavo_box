# Kuavo 人形机器人视觉识别与搬运周转箱

基于 **MuJoCo 3.2.7 + Python 3.10** 的全真物理双足人形机器人（乐聚 Kuavo S45）工业车间自主搬运仿真工程。支持在 4 联三层货架与双工位扩展车间中，完成**纯相机视觉搜箱与三层位姿估计、500 Hz 真物理双足下蹲与双臂纯物理抱取、头部 Livox Mid-360 激光雷达建图跟踪、2D 栅格 A\* 全局路由 + 25 Hz 硬可行 MPPI 动静态避障**，以及放置视觉核验与空手返程闭环。

> 供 AI 编程助手快速接手的架构地图、代码入口与分层测试说明详见 [CLAUDE.md](CLAUDE.md)。

---

## 1. 核心能力概览

- **全真物理自由浮动双足（`freebase`，默认模式）**：基于 Kuavo `biped_s45` 6-DOF `<freejoint/>`、28 路 500 Hz 纯力矩执行器、26 个鞋底真实地面碰撞体与 10 处全身连杆碰撞体，集成官方 50 Hz ONNX AMP-RL 步行策略（`robots/kuavo/policy_v45_amp.onnx`）与 `FreebaseNavigator` 三档速度闭环控制；同时保留 `planar` 兼容基线（12-DOF 解析腿部 IK + 3-DOF 平面平衡引导）。
- **4 联 × 3 层货架双向取放与真物理下蹲**：支持 `R-01`~`R-04` 四个三层货架（下层 `L1=0.44 m` / 中层 `L2=0.82 m` / 上层 `L3=1.20 m`）西/东双向接近；下层抓取通过 `FreebaseSquatController`（500 Hz 矢状面 IK + 足底支反力前馈 + CoM 闭环）完成平滑深蹲、抱箱、起身并无扰切回 AMP-RL 步行。
- **零真值泄漏的多色多面视觉感知**：支持 `red / blue / green` 三色 2×3 六料格注塑箱（12 个结构碰撞体），通过 `BoxDetector` 顶面+立面融合定位、`MultiFrameBoxFilter` 多帧离群剔除及 `MultiTierRackSearcher` 跨货架主动巡检，纯视觉反推目标货架、接近侧与层高；落台后由 `PlaceChecker` 执行顶面点云 SVD 倾角与四角入框核验。
- **头部激光雷达感知与动静态避障**：头部倒装 Livox Mid-360 3D 激光雷达（10 Hz）驱动 `LidarObstacleTracker` 聚类与速度估计，结合 `GlobalGridPlanner`（2D 栅格 A\* 实时重规划）、`LocalMPPIAvoidance`（25 Hz 硬可行 MPPI + 100 Hz 安全监控 + `ArmSweepChecker`）与 500 Hz 障碍碰撞锁存，在随机静态障碍（堆叠箱/静止 AMR）与车间随机路径动态行人环境下实现零碰撞转运。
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
│   ├── box_detector.py              # 多色三层周转箱顶面+立面融合检测与多帧滤波
│   ├── multi_tier_search.py         # 零真值多货架×三层主动视觉巡检与纯视觉层高推断
│   ├── lidar_obstacle_tracker.py    # 头部 Livox Mid-360 点云聚类与动态目标速度跟踪
│   └── place_checker.py             # 工作台放置区域 SVD 倾角与入框核验
├── planning/
│   ├── global_planner.py            # 2D 栅格 A* 全局路径规划器（支持雷达实时重规划）
│   ├── stand_planner.py             # 货架双侧与双工位站位规划、可达性筛查
│   ├── grasp_points.py              # 分层抓点与阶段目标 SE(3) 位姿生成
│   └── state_machine.py             # 18 状态任务有限状态机（含 formal_mode 真值门禁）
├── control/
│   ├── amp_rl_controller.py         # 乐聚 kuavo_v45 50 Hz ONNX AMP-RL 策略与 500 Hz 腿部 PD
│   ├── freebase_navigator.py        # 自由浮动双足三档速度闭环、阻尼与刹车滞回导航器
│   ├── squat_controller.py          # L1 下层抓取 500 Hz 准静态深蹲/起身平衡控制器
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
├── tests/                           # 共 91 项单元、物理、避障、三层抓取与扩展车间 E2E 测试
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
#    窗口热键：R / Backspace 重新开始，Space / P 暂停/继续
python -m experiments.run_single_demo --viewer

# 2. 固定基准位（R-01 中层蓝箱、零扰动、无随机障碍、无行人）+ 录屏
python -m experiments.run_single_demo --fixed-baseline --record-video --output-dir experiments/results/freebase_demo

# 3. 指定货架 / 层高 / 颜色 / 起终点 / 障碍数 / 关闭动态行人
python -m experiments.run_single_demo \
  --seed 42 --rack-id R-02 --shelf-level low --box-color green \
  --start-id S-01 --goal-id ST-02 --obstacles 3 --no-pedestrian --viewer

# 4. 指定极限箱体位姿偏移（与 --fixed-baseline 互斥）
python -m experiments.run_single_demo --dx 0.015 --dy 0.11 --dyaw 20 --output-dir experiments/results/corner_demo

# 5. 保留 planar 兼容基线演示
python -m experiments.run_single_demo --fixed-baseline --physics-mode planar --record-video --output-dir experiments/results/fixed_demo
```

主要 CLI 参数一览（完整列表见 `python -m experiments.run_single_demo --help`）：
- `--physics-mode {freebase,planar}`：物理仿真模式（默认 `freebase`）。
- `--seed INT` / `--fixed-baseline`：复现指定种子或切回零扰动固定基准。
- `--rack-id {R-01..R-04}` / `--shelf-level {low,mid,high}` / `--box-color {red,blue,green}`：指定目标料箱位置、层高与颜色。
- `--start-id {S-01..S-04}` / `--goal-id {ST-01,ST-02}`：指定起始待机位与目标工位。
- `--obstacles INT` / `--no-pedestrian` / `--pedestrian-speed FLOAT` / `--avoidance {none,static,dynamic}`：配置静态障碍物数量、动态行人及走廊演示柱模式。
- `--viewer` / `--speed FLOAT` / `--hold-end FLOAT` / `--record-video` / `--output-dir PATH`：可视化、录屏与输出目录控制。

### 批量试验、边界压测与视觉评估
```bash
# 开发扰动集批跑与分析出图
python -m experiments.run_batch_trials --seeds configs/dev_seeds.yaml --output experiments/results/dev_trials.csv --evidence-root experiments/results/dev_trials_evidence --overwrite
python -m experiments.analyze_results --input experiments/results/dev_trials.csv --out-dir experiments/results/dev_report

# 确定性极限边界压测（9 项纯物理 + 1 项 gated_weld）
python -m experiments.run_boundary_stress --output-dir experiments/results/boundary_stress

# 多扰动位姿视觉回归评估（WSL/Linux 离屏渲染可按需加 MUJOCO_GL=glfw）
python -m experiments.eval_scene_vision --output-dir experiments/results/scene_vision_eval
```

### 运行测试（共 91 项）
```bash
# 快速核心契约与模块单元测试
python -m pytest -q tests/test_contracts.py tests/test_planning_m3.py tests/test_scene_m1.py tests/test_perception_m2.py tests/test_control_m4.py

# 三层货架抓取、多面视觉与 500 Hz 下蹲专项测试（8 tests）
python -m pytest -q tests/test_three_tier_grasp.py

# 扩展车间多障碍、双向取放与动态行人专项测试（6 tests）
python -m pytest -q tests/test_workshop_optimization.py

# 局部 MPPI 避障与自由浮动双足物理测试（24 + 18 tests）
python -m pytest -q tests/test_local_avoidance.py tests/test_freebase_physics.py

# 全量回归测试（含多个长耗时 E2E 仿真）
python -m pytest -v
```

---

## 4. 当前开发进度与已知问题（交接状态）

### 已完成进度（已验证可运行）
- **运动控制与避障主线（Stage 1–4）**：500 Hz 障碍碰撞锁存、100 Hz 速度闭环与超速阻尼/刹车滞回、25 Hz 硬可行 MPPI + 100 Hz 安全监控 + `ArmSweepChecker` 挥臂防碰守卫、动作重叠与预凝视均已集成并通过回归测试。
- **真实扩建车间场景**：4 联三层货架（`R-01`~`R-04`）双向取放、红/蓝/绿三色 2×3 六料格箱、双目标工位（`ST-01`/`ST-02`）、连续随机起终点、2~4 个静态障碍（堆叠箱/静止 AMR）、车间随机路径动态行人、头部倒装 Livox Mid-360 激光雷达跟踪 + 2D 栅格 A\* 实时重规划 + 19-arc 3D 路径可视化均已打通。
- **三层货架抓取与零真值巡检（最新开发进度）**：已实现 `MultiTierRackSearcher` 跨货架×三层主动视觉巡检、`BoxDetector` 顶面+立面融合三色检测与 `MultiFrameBoxFilter`、`FreebaseSquatController` 500 Hz 真物理深蹲/起身与 AMP-RL 无扰切换，以及 `low/mid/high` 三层差异化抓姿与离架流程。固定基准下 `tests/test_three_tier_grasp.py`（含上/中/下三层纯视觉纯物理闭环 + `R-02` 跨货架绿箱巡检）及核心单元测试均通过。

### 当前已知问题与待解决事项
1. **[P0] 上层货架（`high`）在随机位姿扰动下 `CLEAR_RACK` 偶发掉箱**
   - **已复现样本**：`seed=13239`（原始日志保留在 `experiments/results/single_demo/events.json` 与 `trajectory.csv`），工况为 `R-01` `high` 层（`1.20 m`）红箱，带偏移 `dy=-0.065 m, dyaw=+9.8°`，开启 3 个静态障碍与动态行人。
   - **复现命令**：
     ```bash
     python -m experiments.run_single_demo --seed 13239 --viewer
     ```
   - **现象与排查线索**：`PERCEIVE_BOX`（`6.94 mm`）、`RECHECK`（`2.43 mm`）、`GRASP_CLOSE` 与 `LIFT_BOX`（抬升 `0.148 m`）均成功，但闭合至抬升期间机身航向持续漂移（`base_yaw` 从 `+0.08 rad` 偏至 `-0.22 rad`），导致 `CLEAR_RACK`（`pull_in` → `walk_back` → `lower_tuck`）阶段左臂 IK 跟踪误差发散（`63 mm → 212 mm → 493 mm`），最终在 `t=42.8 s` 双侧接触失联、箱体跌落（`FAIL_SAFE`，`tuck_completed=false`）。
   - **相关代码**：`experiments/runner.py`（`fb_high_clear_phase` 段，约 L2601–L2646）、`configs/control_freebase_config.yaml`（`tier_grasp_profiles.high`，L45–L54）。
   - **延伸待办**：目前三层抓取仅验证了固定基准与少量种子，**尚未完成 `low/mid/high` × 随机位姿偏移 × 多障碍/动态行人的大样本随机泛化压测与鲁棒性收口**。
2. **[P1] 全随机多货架 + 动态行人场景下 `PERCEIVE_BOX` 搜箱耗时偏长**
   - 在上述 `seed=13239` 运行中，`PERCEIVE_BOX` 阶段耗时 `26.91 s`（随机起点跨通道巡检叠加动态行人避让停车 `contact_stop_ticks=847`），需进一步优化巡检路径排序与空手巡检期的动态让行策略。
3. **[P1] 批跑与边界压测入口仍默认指向旧 `planar` 基线**
   - `experiments/run_batch_trials.py` 与 `experiments/run_boundary_stress.py` 默认加载 `configs/scene_config.yaml` / `configs/control_config.yaml`（`planar` 模式），尚未切换或扩展为 `freebase` 三层扩展车间的批量泛化压测入口。
4. **[P2] 架构与场景遗留项**
   - `experiments/runner.py` 中 `run_episode` 单函数已超 3,300 行（L276–L3669），`freebase` 三层分相逻辑与通用状态机高度耦合，建议后续按阶段拆分模块。
   - `scene/factory_decor.xml` 中的厂房四面墙与输送线等均为纯视觉几何（`contype=0`），不提供物理围墙阻挡。
   - `configs/eval_seeds.yaml` 默认 `locked: false`（直接用其运行 `run_batch_trials.py` 会触发锁定门禁，演练需加 `--allow-unlocked`）。

---

## 5. 核心工程契约与复位说明

- **严格数据隔离**：正式模式（`formal_mode=True`, `debug_gt=False`）严禁感知、规划、避障与控制器读取任何箱体或行人真值；`FactoryEnv.get_ground_truth_for_eval()` 仅用于回合结束后的离线误差与成败核验。
- **坐标系约定**：统一使用米（`m`）与弧度（`rad`）；箱体局部系 `+X` 短边前向（`0.24 m`）、`+Y` 长边左向（`0.34 m`）、`+Z` 向上（`0.18 m`）；左右手 `ee_left / ee_right` 掌心法向分别为 `-Y_ee / +Y_ee`；MuJoCo 相机系与 OpenCV 光学系转换矩阵为 `diag(1, -1, -1)`。
- **环境复位**：每次试验前必须调用 `FactoryEnv.reset(...)` 执行 `mj_resetData`、关节与控制器积分清零、辅助约束解除及碰撞统计清零，待箱体静置稳定后开始任务。
- **第三方模型与许可证**：Kuavo `biped_s45` 模型与 `policy_v45_amp.onnx` 来源及修改记录见 [robots/MODEL_SOURCES.md](robots/MODEL_SOURCES.md)（MIT License）。
