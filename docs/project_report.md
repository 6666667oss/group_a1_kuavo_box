# A1 组结课项目报告｜Kuavo 人形机器人视觉识别与搬运周转箱

> **项目定位**：智能产线 A→B→C 展示线第一环（A1 组，5 人团队）  
> **代码基线**：`b4a2845` ｜ **配置快照**：`scene_config: v0.4-kuavo-s45-biped-gait` / `control_config: v0.4-kuavo-s45-biped-gait`  
> **运行环境**：Windows 11 + Python 3.10.22 + MuJoCo 3.2.7 + NumPy 1.26.4 + OpenCV 4.10.0.84
>
> **更新提示（2026-12-18）**：本报告正文仍保留 `b4a2845` 的 planar 基线叙述；最新代码已默认 `freebase`，并完成场景美化（蓝色周转箱改为 2×3 六料格结构，新增纯视觉厂房/输送线装饰）。场景改动、合并后 37 passed 与视觉回归实测见 [scene_beautify_report.md](scene_beautify_report.md)。

---

## 1. 视频任务分析与 A1 任务拆解

### 1.1 真实产线作业拆解
智能产线 A→B→C 展示链中，A 环节负责将料架上的蓝色原料周转箱整箱稳定转运至下游检测/加工工位前方工作台，供 B 环节（双臂移动机器人箱内散件取件）与 C 环节（装配上料）衔接。真实视频核心作业序列可归纳为六步：**自主巡检定位 → 料架前精对准 → 双臂无碰撞抱取与抬离 → 通道稳定持箱转运 → 目标区调向落台与复核 → 空手回程复位**。

### 1.2 仿真系统与真实视频的主要差异及处理
| 对比维度 | 真实视频整机 | 本组 MuJoCo 仿真基线（A1） | 差异原因与合规处理 |
|---|---|---|---|
| 机器人本体 | 乐聚 Kuavo 整机步态+双臂协同 | 乐聚官方 MIT 开源 `biped_s45`（保留躯干、头部 2-DOF、双臂 7-DOF×2 及 **下肢 12-DOF 全部可动关节与执行器**） | 接入 `BipedalGaitController` + 6-DOF 腿部 IK 实现真实双腿交替迈步；躯干防倾倒平衡依据课程 §3.3 采用 3-DOF 平面引导，避免无约束 ZMP 摔倒风险 |
| 抓取末端 | 仿生多指灵巧手抓取 | 手掌体装配 `condim="6"` 防滑摩擦块（`zarm_l7_link` / `zarm_r7_link`） | 默认采用纯物理抱取（`assistance_mode="none"`）；仅保留门控 `gated_weld` 作为异常兜底 |
| 物料与环境 | 真实车间光照、不规则箱体 | 高饱和度纯蓝箱体 `0.34×0.24×0.18 m`（`1.0 kg`）、两层简化碰撞体料架及工作台目标框 | 保障物理仿真稳定与可重复，严禁正式模式在线读取任何仿真箱体真值 |

---

## 2. 场景搭建与模型配置（M1）

### 2.1 模型来源与改编记录
- **官方来源**：`LejuRobotics/kuavo-ros-opensource`（MIT License，commit `a022a9cbb8327d63912e01d3bc7dc68f7936b6ff`），拉取 `biped_s45.xml` 及 30 个 STL 网格至 [robots/kuavo/](../robots/kuavo/)，来源明细见 [robots/MODEL_SOURCES.md](../robots/MODEL_SOURCES.md)。
- **本组修改**：
  1. 在 [kuavo_s45_planar.xml](../robots/kuavo/kuavo_s45_planar.xml) 中保留躯干平衡引导 `base_x / base_y / base_yaw`，同时**完整恢复官方 12-DOF 下肢真实可动关节、惯量、限位与力矩执行器**（`leg_l1..6_joint` / `leg_r1..6_joint`）及脚底 `l_foot_sole` / `r_foot_sole` 检测点，与双臂/头部控制权限彻底隔离；
  2. 为左右手掌增添防滑接触块（`left_palm_geom` / `right_palm_geom`，`condim="6"`，`friction="1.8 0.25 0.05"`）及 `ee_left` / `ee_right` 末端坐标系 Site；
  3. 头部配备基座俯角 `32°` 的 `head_cam`（`640×480`, `fovy=58°`），并配 `zhead_1_joint` / `zhead_2_joint` 颈部主动云台。

### 2.2 产线场景参数与随机复位（`scene/factory_scene.xml` + `scene/env.py`）
- **两层原料架**：中心 `(1.20, 0.0, 0.0)`，前缘 `x=1.00 m`，第 2 层取箱层台面高 `0.82 m`，箱底距四立柱留出安全净空；
- **蓝色周转箱**：局部系 `+X` 短边 `0.24 m`（前向）、`+Y` 长边 `0.34 m`（左右抓握跨度）、`+Z` 高 `0.18 m`，`mass=1.0 kg`；
- **目标工作台**：位于 `(0.0, -1.50, 0.0)`，台面高 `0.80 m`，黄色目标框 `0.46×0.36 m`（面向 `-pi/2`，对应周转箱长边沿 `X_world` 摆放，调正后每侧留有 `0.06 m` 余量）；
- **安全区随机复位**：`FactoryEnv.reset(seed)` 每次调用 `mj_resetData` 清零关节、控制器积分、`box_grasp_weld` 约束与时钟，按 `np.random.default_rng(seed)` 在 `dx∈[-0.06, 0.06] m`、`dy∈[-0.12, 0.12] m`、`dyaw∈[-20°, +20°]` 采样，并通过 `_box_pose_is_safe` 自动剔除悬空与撞柱位姿后前向静置步进。

---

## 3. 纯视觉感知与坐标对齐（M2）

### 3.1 算法流程（`perception/camera_utils.py`, `box_detector.py`, `place_checker.py`）
1. **HSV 分割与去噪**：对 `head_cam` / `aux_rack_cam` 同步 RGB 图像转 HSV，以 `[100, 120, 60]`~`[135, 255, 255]` 提取蓝色区域，执行 `5×5` 矩形核开闭运算并选取最大连通域；
2. **深度反投影与坐标系转换**：结合垂直视场角 `fovy=58°`（`640×480`）计算针孔内参，将有效深度点 `(u+0.5, v+0.5, d)` 反投影至 OpenCV 光学系 `(+X 右, +Y 下, +Z 前)`，经 `R_mj_opt = diag(1, -1, -1)` 修正后利用同帧相机外参 `(R_world_cam, t_world_cam)` 转到 `world` 系；
3. **顶面矩形拟合与 180° 歧义消除**：截取顶面第 98 百分位附近 `±1.8 cm` 点云，在世界系水平面调用 `cv2.minAreaRect` 拟合长短边中心与方向，以 `+X_box` 短边与料架正前方向量 `rack_fwd` 点积为正消除 180° 翻转歧义，并沿 `±Y_box` 分配左右抓点；
4. **放置核验（`PlaceChecker`）**：在 `VERIFY_RESULT` 阶段仅依赖 `head_cam` 对台面蓝箱顶面点云执行 **SVD 平面法向拟合** 计算倾角（不依赖偏航），检验箱顶实际高度与期望值 `0.98 m` 偏差（`±4 cm`），并检验箱底四角在 `0.46×0.36 m` 目标框内的入框状态与越界距离。

### 3.2 实测视觉精度与证据（基于开发集 `dev_seeds.yaml` 10 种子实测）

| 观测阶段 | 有效/无效帧 | 中心误差均值 (mm) | 中心误差最大 (mm) | 偏航误差均值/最大 (°) | 左抓点误差均值/最大 (mm) | 右抓点误差均值/最大 (mm) | 组内达标线 |
|---|---:|---:|---:|---:|---:|---:|---|
| 起点远距 (`PERCEIVE_BOX`) | 10 / 0 | **8.60** | **9.33** | 0.05 / 0.11 | 8.58 / 9.51 | 8.62 / 9.22 | 均值 ≤15 mm、最大 ≤20 mm（达标） |
| 架前近距 (`RECHECK`) | 10 / 0 | **2.41** | **3.01** | 0.05 / 0.11 | 2.36 / 3.03 | 2.46 / 2.99 | 近距二次复测收敛至 ~2.4 mm（达标） |

![近距二次复测视觉叠图（固定基准位，中心与左右抓点误差 2.1 mm）](figures/fixed_recheck_overlay.png)

![开发集远距与近距视觉中心及左右抓点误差统计](figures/dev_perception_errors.png)

---

## 4. 任务规划与 18 状态机（M3）

### 4.1 站位筛选与 18 状态转换逻辑（`planning/`）
- **站位规划（`StandPlanner`）**：在料架前 `0.42–0.50 m` 候选距离上综合躯干净空（`≥0.18 m`）、双臂可达空间及料架立柱间隙筛选合法站位；转运路径经由安全撤出点 `(0.82, y)` 回到中心无遮挡走廊，再转向 `-pi/2` 停靠在工作台前 `0.46 m` 站位；
- **严格数据隔离门禁**：`TaskStateMachine(formal_mode=True)` 在源码层面硬拦截所有 `source != "camera_vision"` 的观测，杜绝正式模式误读真值；
- **有限重试与失效安全**：初识别最多重试 `2` 次（第 2 次起切换 `aux_rack_cam`），到架复测偏差超 `6 cm / 12°` 允许重规划站位 `1` 次；每个非终止状态均设独立超时，异常立即转入 `FAIL_SAFE` 停止推进并在落盘 `events.json` / `fail_frame.png` 后才允许复位。

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> PERCEIVE_BOX : 记录起点
    PERCEIVE_BOX --> PLAN_STAND : camera_vision 有效
    PERCEIVE_BOX --> PERCEIVE_BOX : 重试 <= 2 (切换 aux_rack_cam)
    PERCEIVE_BOX --> FAIL_SAFE : 识别失败/超时
    PLAN_STAND --> APPROACH_RACK : 站位筛查通过
    APPROACH_RACK --> RECHECK : 到位停车
    RECHECK --> PLAN_STAND : 偏差超限 (<= 1 次重站位)
    RECHECK --> PRE_GRASP : 生成双侧预抱目标
    PRE_GRASP --> GRASP_CLOSE : 双手到位
    GRASP_CLOSE --> LIFT_BOX : 双侧接触稳定 >= 0.3 s
    LIFT_BOX --> CLEAR_RACK : 抬离指令完成
    CLEAR_RACK --> TRANSPORT : 沿法向直退离架
    TRANSPORT --> ALIGN_PLACE : 转运抵达工作台前
    ALIGN_PLACE --> LOWER_BOX : 长边及中心对齐
    LOWER_BOX --> RELEASE_RETREAT : 下降 ≥0.4 s 后台面承重确认
    RELEASE_RETREAT --> VERIFY_RESULT : 先撤臂后退再静置 1 s
    VERIFY_RESULT --> RETURN_HOME : 放置核验通过
    RETURN_HOME --> SAFE_POSTURE : 空手回到起点
    SAFE_POSTURE --> DONE : 安全收臂稳定 1 s
    DONE --> [*]
    FAIL_SAFE --> [*]
```

---

## 5. 运动与双臂协同控制（M4）

- **非阻塞移动与 12-DOF 双足步态控制（`BaseController`, `BipedalGaitController`）**：100 Hz 主循环每周期计算速率限幅指令写入 `act_base_x/y/yaw`（空手 `0.45 m/s`，持箱降速至 `0.22 m/s`）；同时将机体局部速度 `(vx_body, vy_body, omega_z)` 送入 `BipedalGaitController`，通过平滑摆线与无打滑支撑相位解算左右脚 3D 位置并调用解析 **6-DOF 腿部 IK**（`solve_leg_ik_6dof`，精确补偿脚底前偏 `3 cm` 与矢状面水平约束）实时驱动 12 个下肢伺服执行器实现行走、倒退离架与转弯迈步，停稳后平稳回正；
- **双臂数值 DLS-IK（`DualArmIK`）**：直接基于 `mujoco.mj_jacSite` 求解 7-DOF 左/右臂增量 $\Delta q = J^T (J J^T + \lambda^2 I)^{-1} e$（阻尼 $\lambda=0.05$，姿态权重 $0.5$，单步限幅 $0.05\text{ rad}$），实测轨迹中双臂末端跟踪误差稳态 `< 0.5 mm`、瞬态峰值 `< 2.5 mm`；
- **五次多项式插值与持箱水平参考系（`DualArmTrajectory`, `GraspController`）**：预抱→闭合（`1.2 s`）采用五次多项式平滑速度与加速度防止撞飞箱体，内收压紧量 `grasp_squeeze_m=0.025 m` 下双掌对箱体形成约 `19 N` 对称法向夹持力；抬升后将左右手相对底座位姿锁存于平滑水平参考系并持续跟随底盘转弯与制动。

![固定基准位单次闭环控制、接触力、箱体高度与底盘轨迹诊断曲线](figures/fixed_control_curves.png)

---

## 6. 仿真实验与极限边界压测结果（M5）

### 6.1 固定基准位与开发扰动集（`dev_seeds.yaml`, n=10）汇总
> 所有测试均强制 `debug_gt=False`（`camera_vision`）且默认 `assistance_mode="none"`（纯物理抱取）。

- **固定基准位单次演示（`fixed_demo`, seed=0）**：终态 `DONE`，五阶段全 `SUCCESS`，耗时 **`26.41 s`**，最大离架高度 **`0.1410 m`**，落台越界 **`0.0 m`**、倾角 **`0.0°`**，空手返程误差 **`0.0000 m / 0.0°`**，完整生成画中画演示视频 `experiments/results/fixed_demo/demo.mp4`。
- **开发扰动集 10 次批跑（`dev_trials.csv`, seeds 101–110）**：
  - 完整自主成功率：**`10 / 10 (100.0%)`**，放置通过数 `10`，返程失败数 `0`，人工干预 `0` 次；
  - 5 阶段成功率与累计通过率：识别、抓取、搬运、放置、返程均达 **`100.0%`**；
  - 回合耗时：`mean = 26.528 s`, `std = 0.307 s`；
  - 物理操作离线核验：离架高度 `0.1409–0.1410 m`（均值 `0.1410 m`），放置越界均值为 `0.0000 m`、倾角 `0.00°`，返程位置误差均值为 `0.0000 m`、航向 `0.00°`。

![开发扰动集各阶段成功率与耗时分布](figures/dev_stage_rates.png)

![开发扰动集全回合耗时分布直方图](figures/dev_duration_hist.png)

### 6.2 确定性极限边界压测与 `gated_weld` 机制对照（`run_boundary_stress.py`）

| 工况编号 | 偏移 `(dx m, dy m, dyaw°)` | 模式 | 终态与 5 阶段结果 | 耗时 (s) | 离架高度 (m) | 落台越界 / 倾角 | 视觉误差 `[远, 近]` (mm) |
|---|---|---|---|---:|---:|---|---|
| `B01_baseline_zero` | `(0.0, 0.0, 0.0)` | `none` | DONE（全 `SUCCESS`） | 26.41 | 0.1410 | `0.0000 m / 0.00°` | `[8.39, 2.85]` |
| `B02_max_dx_pos` | `(0.06, 0.0, 0.0)` | `none` | DONE（全 `SUCCESS`） | 26.63 | 0.1409 | `0.0000 m / 0.00°` | `[10.93, 1.98]` |
| `B03_max_dx_neg` | `(-0.06, 0.0, 0.0)` | `none` | DONE（全 `SUCCESS`） | 26.22 | 0.1410 | `0.0000 m / 0.00°` | `[7.51, 2.75]` |
| `B04_max_dy_pos` | `(0.0, 0.12, 0.0)` | `none` | DONE（全 `SUCCESS`） | 26.94 | 0.1410 | `0.0000 m / 0.00°` | `[8.39, 2.70]` |
| `B05_max_dy_neg` | `(0.0, -0.12, 0.0)` | `none` | DONE（全 `SUCCESS`） | 25.96 | 0.1410 | `0.0000 m / 0.00°` | `[8.41, 2.72]` |
| `B06_max_yaw_pos` | `(0.0, 0.0, 20.0)` | `none` | DONE（全 `SUCCESS`） | 26.66 | 0.1410 | `0.0000 m / 0.00°` | `[8.79, 2.74]` |
| `B07_max_yaw_neg` | `(0.0, 0.0, -20.0)` | `none` | DONE（全 `SUCCESS`） | 26.47 | 0.1410 | `0.0000 m / 0.00°` | `[9.31, 2.02]` |
| `B08_corner_pos_yaw_pos` | `(0.015, 0.11, 20.0)` | `none` | DONE（全 `SUCCESS`） | 27.11 | 0.1410 | `0.0000 m / 0.00°` | `[9.10, 2.08]` |
| `B09_corner_neg_yaw_neg` | `(-0.015, -0.11, -20.0)` | `none` | DONE（全 `SUCCESS`） | 25.93 | 0.1410 | `0.0000 m / 0.00°` | `[9.64, 2.05]` |
| `B10_gated_weld_check` | `(0.0, 0.08, 15.0)` | `gated_weld` | DONE（全 `SUCCESS`） | 27.44 | 0.1443 | `0.0000 m / 0.00°` | `[9.25, 2.69]` |

> **关键发现记录**：在极限边界压测中，曾发现若将 `box_grasp_weld` 锚点绑定在高度恒定的 `base_link` 上，`LIFT_BOX` 阶段会导致箱体滞留在原高度（`0.0002 m`），被离线复核准确拦截为 `FAIL_STAGE=LIFT_BOX`。将该锚点改绑至左手腕末端刚体 `zarm_l7_link` 后，`B10_gated_weld_check` 按门控逻辑在 `4.88 s` 双侧稳定接触后开启、随双臂实测抬离 `0.1443 m`，并在工作台承重确认后于 `18.90 s` 顺利解除。`B10` 仅作为门控辅助功能验证，**不混入纯物理成功率（`B01–B09` 为 `9/9`）**。

### 6.3 全真物理自由浮动双足升级实测（`--physics-mode freebase`, 默认全真物理模式）

为进一步消除 3-DOF 平面防倾倒引导带来的工程简化，本组引入乐聚官方 `kuavo_v45` AMP-RL 步行策略（`robots/kuavo/policy_v45_amp.onnx`）与全自由浮动模型 `robots/kuavo/kuavo_s45_freebase.xml`：移除底座所有平面约束，保留 **6-DOF `<freejoint/>`、28 个 500 Hz 纯力矩执行器、26 个鞋底地面碰撞体及 10 处全身连杆碰撞体**，同时将左右手掌升级为贴合官方五指手轮廓的 **各 5 块刚体碰撞体**（四指掌面、掌根、两段大拇指胶囊与圆柱手腕）并施加手—箱局部 `<pair>` 切向静摩擦刚度 `solreffriction="0.0015 1.0"`。在运动稳定性方面，开启对齐官方 `AmpWalkController.cpp` 的 **外部手臂观测隔离（`arm_obs_isolation: true`）** 与低通持箱防抖（`base_level_alpha: 0.08`），并在 `FreebaseNavigator` 中落地 **三档载荷物理标定前馈 + 低频前向/分档侧向速度阻尼闭环 + 连续余弦衰减弧线转向 + 提前平滑减速制动曲线 + 连续指令斜率限幅器（Slew-Rate Limiter）+ 离架刹稳门禁与异常失控兜底保护**，配合双臂 `qfrc_bias` 重力前馈、13° 自然内收抓姿、`CLEAR_RACK` 胸前对称三轴居中收臂、外展高位撤臂及体侧弧线垂臂。全程严守 `camera_vision` 纯相机感知与 `assistance_mode="none"` 纯物理无吸附夹持，最新实测结果如下：

| 测试工况 | 终态与 5 阶段结果 | 耗时 (s) | 最大离架高度 (m) | 落台越界 / 倾角 | 最低躯干高 (m) / 最大倾角 (°) | 平均足底支反力 (N) | 返程位置/偏航误差 |
|---|---|---:|---:|---|---|---|---|
| `--fixed-baseline`（离线固定基准） | `DONE`（全 `SUCCESS`） | 39.89 | 0.1271 | `0.0 m / 0.0°` | `0.8583 m / 2.54°` | 571.3 | `0.0137 m / 3.932°` |
| `--fixed-baseline --viewer`（3D 实时窗口） | `DONE`（全 `SUCCESS`） | 38.92 | 0.1271 | `0.0 m / 0.0°` | `0.8588 m / 3.62°` | 573.1 | `0.0382 m / 5.234°` |
| `--seed 1`（随机偏置+偏航） | `DONE`（全 `SUCCESS`） | 46.66 | 0.1268 | `0.0 m / 0.0°` | `0.8585 m / 4.39°` | 572.5 | `0.0321 m / 4.813°` |
| `--seed 2`（随机偏置+偏航） | `DONE`（全 `SUCCESS`） | 48.73 | 0.1265 | `0.0 m / 0.0°` | `0.8608 m / 4.02°` | 573.2 | `0.0051 m / 2.337°` |
| `--seed 3`（随机偏置+偏航） | `DONE`（全 `SUCCESS`） | 41.14 | 0.1276 | `0.0 m / 0.0°` | `0.8558 m / 2.80°` | 573.4 | `0.0287 m / 2.250°` |

在覆盖 `fixed` 与 `seed 1~9` 的 10 组泛化压测中全部 **`10 / 10` 五阶段 `SUCCESS`**（平均耗时 `42.13 s`），行走期躯干俯仰均值由优化前的 `2.92°` 降至 `0.68°`（持箱最大前倾由 `8.60°` 降至 `2.34°`）、滚转标准差由 `1.20°` 降至 `0.67°`、单回合平均急刹次数由 `6.7 次` 降至 `1.4 次`（`seed 8` 达到 `0 次` 急刹）。机器人真实双足承载整机约 `56.8 kg`（足底平均支反力约 `571–574 N`）自平衡平稳迈步、转身、倒退与持箱搬运，全程无摔倒、无掉箱、手部无穿模且落台零越界；原有 30 项 `planar` 基线测试与新增 6 项 `freebase` 专项测试合计 **36 passed, 0 failed**。

### 6.4 正式 10 次随机扰动验收结果（`configs/eval_seeds.yaml`）
- **当前状态**：`locked: false`、`confirmed_with_teacher_and_a2: false`（`run_batch_trials.py` 已置入正式锁定门禁拦截）。
- **待线下操作**：**[待与教师及 A2 组核对 10 个互不重叠正式种子并将 `locked: true` 后执行完整批跑，随后将 `formal_report/summary.md` 表 B.1 与失败分析填入本节]**。

---

## 7. 1 号 Yhand Mini 真实灵巧手实验（表 C.1 框架）

- **实验设计**：独立于 MuJoCo 在共享 1 号 Yhand Mini 工位按与 A2 组错峰时段执行 ≥20 次实验：
  - 基准组 1：小纸盒 × 整手包络握持（5 次）
  - 对照组：小纸盒 × 三指捏取（5 次，Day 11 与基准组 1 同物同起点按 5 对交替、同人轮换先后）
  - 基准组 2：柱状物 × 环抱握持（5 次，Day 12）
  - 基准组 3：带提手轻质模型 × 抓提手/挂钩握持（5 次，Day 12）
- **自动化汇总与当前状态**：原始记录模板位于 [yhand_exp/yhand_trials.csv](../yhand_exp/yhand_trials.csv)，照片/视频索引模板位于 [yhand_exp/media_index.md](../yhand_exp/media_index.md)；数据录入后运行 `python -m experiments.analyze_yhand` 即可自动生成表 C.1 汇总与 `yhand_comparison.png` 对照图。**[当前实测结果待线下 20 次实验完成后如实填入]**。

---

## 8. 开源来源、工程简化、五人分工与系统局限

1. **来源分类披露**
   - **直接复用**：乐聚官方 `biped_s45` MJCF 连杆/网格资产（MIT 协议）及 MuJoCo / OpenCV / NumPy / PyYAML / Matplotlib 标准算子；
   - **修改后使用**：将 `biped_s45` 骨盆改为 `planar_3dof_base` 并补充双掌防滑碰撞体与末端 Site；
   - **本组独立实现**：产线场景 `factory_scene.xml`、视觉识别与放置法向核验模块（`perception/`）、站位/抓点/18 状态 FSM（`planning/`）、非阻塞移动与双臂 DLS-IK/持箱控制（`control/`）、闭环执行器/边界压测/自动化分析工具（`experiments/`）及 27 项单元测试（`tests/`）；AI 辅助工具用于代码框架搭建、测试编制与文档结构整理，所有几何坐标、物理参数与闭环结果均经过全量实测核验。
2. **已知工程简化与系统局限**
   - **简化条件**：保留完整 12-DOF 下肢步态与 14-DOF 双臂运动学，但躯干防倾倒平衡采用 `planar_3dof_base` 平面引导替代无约束自由浮动底座 ZMP 自平衡步行；采用双掌平面高摩擦防滑垫替代灵巧手指关节全闭环接触规划；
   - **局限与改进方向**：当前纯视觉分割针对高饱和纯蓝矩形箱体设计，若现场出现强反光、多同色背景物体或箱体高度变更，需升级 HSV 阈值为标签/学习分割并补充深度多面点云拟合；同时当前 3-DOF 底座虽保留无障碍走廊转运规划，若遇动态障碍物尚需接入实时避障重规划。
3. **五人团队分工**：`M1`（场景/模型/移动封装）、`M2`（HSV+深度视觉与放置核验）、`M3`（站位/抓点/18 状态机）、`M4`（DLS-IK/插值/抓持控制）、`M5`（公共接口/闭环执行/批跑分析/Yhand 与文档统稿），详细联调记录与姓名核查表见 [docs/repro_checklist.md](repro_checklist.md) 与 [docs/integration.md](integration.md)。
