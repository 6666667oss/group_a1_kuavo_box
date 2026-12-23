# A1 组项目｜Kuavo 人形机器人视觉识别与搬运周转箱

> **项目定位**：智能产线 A→B→C 展示线第一环（A1 组，5 人团队）  
> **共用实物设备**：1 号 Yhand Mini 仿生机械手（与 A2 组错峰共用，独立实验与评分）  
> **任务书依据**：[docs/group_a1_project_plan_v2.md](docs/group_a1_project_plan_v2.md)

---

## 1. 三周核心目标与评分构成

在固定箱位跑通全程，随后通过 10 个独立随机种子改变箱体在料架上的位置和朝向完成独立试验：每次从起点出发，靠相机定位蓝箱，双臂抱箱离架，转运至工作台目标区，放稳并视觉复核后空手返回起点并恢复安全姿态。

1. **仿真主系统（65 分）**：场景搭建与模型配置（10）、视觉感知（15）、任务规划（15）、运动控制与任务完成（25）。
2. **仿真 10 次随机扰动实验（10 分）**：独立运行登记的正式 10 个随机种子，输出表 B.1 原始数据、各阶段成功率、耗时统计与失败分析。
3. **1 号 Yhand Mini 真实灵巧手实验（10 分）**：独立于 MuJoCo 完成 3 类物体 × 5 次（15 次）+ 纸盒三指捏取对照 × 5 次（5 次）= 至少 20 次抓放记录与媒体索引。
4. **材料与个人答辩（15 分）**：可复现工程、README、6–8 页报告、20 页内 PPT、3 分钟内连续备份视频与个人分工核查表。

---

## 2. 仓库目录结构与五人分工

```text
group_a1_kuavo_box/
├── interfaces.py                # 各模块共享的数据结构与坐标契约（M5 维护）
├── configs/
│   ├── dev_seeds.yaml           # 开发与边界测试集（与正式种子严格隔离）
│   ├── eval_seeds.yaml          # 10 次独立扰动试验的正式随机种子配置
│   ├── scene_config.yaml        # [planar基线] 料架、蓝箱、工作台、目标区与相机参数
│   ├── scene_freebase_config.yaml   # [freebase全真物理] 自由浮动场景与 AMP-RL 策略路径
│   ├── control_config.yaml      # [planar基线] IK 阻尼、插值时长、抬升高度与超时阈值
│   └── control_freebase_config.yaml # [freebase全真物理] 500 Hz 力矩、三档导航与阶段超时
├── robots/
│   ├── kuavo/                   # Kuavo biped_s45 STL/MJCF（freebase_amp_rl 与 planar_3dof）及 ONNX 策略
│   └── MODEL_SOURCES.md         # 模型/权重来源、许可证与本组修改记录
├── scene/                       # [M1] 产线 MJCF 场景（freebase & planar）与 MuJoCo 环境封装
│   ├── factory_scene.xml        # planar 兼容基线场景
│   ├── factory_scene_freebase.xml # freebase 默认全真物理场景
│   ├── factory_decor.xml        # 纯视觉厂房/输送线/标识装饰（全部 contype=0）
│   ├── assets/                  # 自生成标识/警示/墙板纹理与 generate_assets.py
│   └── env.py                   # MuJoCo 环境封装
├── perception/                  # [M2] 蓝色分割、深度反投影、位姿估计与放置核验
├── planning/                    # [M3] 站位规划、抓点生成与 18 状态 FSM
├── control/                     # [M1+M4] AMP-RL 500 Hz 力矩步态、三档自由浮动导航、双臂DLS-IK与抓取控制
├── experiments/                 # [M5] 闭环执行、批跑、边界压测、结果分析与视觉评估
│   ├── analyze_results.py       # [M5] 表 B.1 自动汇总、感知/控制曲线与报告导出
│   ├── analyze_yhand.py         # [M5] 1 号 Yhand Mini 表 C.1 统计与对照出图
│   ├── eval_scene_vision.py     # [M5] 美化后 planar/freebase 多扰动位姿视觉回归评估
│   ├── run_boundary_stress.py   # [M5] 9 项纯物理极限边界 + 1 项 gated_weld 压测
│   ├── run_batch_trials.py      # [M5] 自动化随机批跑（含正式种子锁定门禁）
│   ├── run_single_demo.py       # [M5] 单次任务演示（支持 --dx/--dy/--dyaw 与录屏）
│   ├── runner.py                # [M5] 18 状态闭环执行器与证据落盘
│   └── results/                 # 存放原始 CSV、日志、失败截图与演示视频
├── yhand_exp/
│   ├── yhand_trials.csv         # 1 号 Yhand Mini 20 次实验表 C.1 与媒体索引
│   └── media_index.md
├── docs/                        # 结课报告、PPT 提纲、复现检查表、精选图与联调日志
│   ├── project_report.md        # 结课项目报告正文（含表 B.1 / 边界压测 / 精选图）
│   ├── scene_beautify_report.md # 场景美化与视觉回归验证报告
│   ├── presentation_outline.md  # 16 页结课答辩 PPT 大纲与 Demo Day 10 分钟脚本
│   ├── repro_checklist.md       # Day 19 异机复现核查表与个人分工签字模板
│   └── figures/                 # 精选实测诊断曲线与视觉叠加图
├── tests/                       # 38 项契约、模块单元、12-DOF 步态、全身桌体碰撞、手箱零穿模、行走稳定性、防倒车保护、场景美化与全链路端到端测试
├── requirements.txt             # Python 依赖（Python 3.10 + MuJoCo 3.2.7 + ONNX Runtime 1.23.2）
└── README.md
```

| 角色 | 负责人（待 Day 1 填写） | 主责目录与模块 | 对应开发分支 |
|---|---|---|---|
| **M1 场景与模型** | 待定 | `scene/`、`robots/`、`control/base_controller.py` | `feat/m1-scene-model` |
| **M2 视觉感知** | 待定 | `perception/`、标定与误差表 | `feat/m2-perception` |
| **M3 任务规划** | 待定 | `planning/`、状态机与异常恢复 | `feat/m3-planning-fsm` |
| **M4 运动与控制** | 待定 | `control/`（双臂 IK、插值、抓取与辅助） | `feat/m4-dual-arm-control` |
| **M5 集成与实验** | 待定 | `interfaces.py`、`experiments/`、`yhand_exp/`、`docs/` | `feat/m5-experiments-yhand` |

> **场景美化（2026-12-18）**：蓝色周转箱由实心方块升级为带底板/外壁/加强圈/1 纵 2 横隔板的 **2×3 六料格注塑箱**（外廓 0.24×0.34×0.18 m、质量 1.0 kg 与惯量不变，12 个结构碰撞体全部纳入 `box_geoms` 接触统计，且全部外壁/加强圈均配齐手—箱局部高静摩擦刚度 `<pair>`）；同时加入纯视觉的厂房墙面、标识、输送线、警示地面、料架斜撑/下层料盒与工作台抽屉柜等（全部 `contype=0/conaffinity=0`，不参与物理）。视觉回归：freebase 远距均值 `7.14 mm` / 近距 `2.21 mm`，32/32 工况有效；合并后全量测试 **38 passed**。详见 [docs/scene_beautify_report.md](docs/scene_beautify_report.md)。

---

## 3. 分块并行开发与协作规范

本项目采用 **“契约先行 + 4 线独立并行 + 1 组核心结对”** 的协作模式（详见 [docs/collaboration_guide.md](docs/collaboration_guide.md)）：

- **4 条可独立并行线**：
  - `M2 视觉感知`：用单箱测试图或最小仿真帧即可先行完成 HSV 分割、深度反投影与误差评估。
  - `M3 任务规划`：用 Mock 的 `BoxDetection`、`BaseStatus` 与 `GraspFeedback` 先行完成站位筛选、状态机与数据隔离测试。
  - `M5 批跑与统计`：先行完成 `run_batch_trials.py` 逐回合落盘、表 B.1 输出与分析脚本。
  - `Yhand Mini 实物实验`：与仿真零依赖，按与 A2 组错峰预约时段独立开展。
- **1 组强耦合结对关键路径（M1 ↔ M4）**：
  - Kuavo 的移动控制与双臂 IK 共享同一个仿真物理实例，**Day 1–5 必须由 M1 与 M4 结对**锁定关节写入权限并打通“空手共控 → 固定位抱抬 12 cm”。
- **三条防返工工程契约**：
  1. **非阻塞步进**：`base_controller.py` 不可在内部使用阻塞式 `while` 循环，必须由主循环按控制周期驱动。
  2. **局部坐标系先锁定**：Day 2 前必须在 [docs/integration.md](docs/integration.md) 中锁定箱体局部坐标轴定义与末端 `ee_left/ee_right` 掌心法向轴。
  3. **分支合并规范**：每个模块在对应 `feat/m*-*` 分支开发，提 PR 合入 `main` 前须附运行命令、测试结果并确保不破坏 `tests/test_contracts.py`。

---

## 4. 环境安装与运行命令（已锁定环境：Python 3.10 + MuJoCo 3.2.7）

```bash
# 1. 创建独立 Conda 环境（推荐 Python 3.10，避开 Python 3.13/NumPy 2.x 兼容坑）
conda create -p D:\conda-envs\kuavo_a1 python=3.10 -y
# 或在队友电脑上使用环境名：conda create -n kuavo_a1 python=3.10 -y

# 2. 安装精确锁定的依赖版本
pip install -r requirements.txt

# 3. 运行全量契约、M1–M5 单元、双足步态、全身桌体碰撞、手箱零穿模、行走稳定性、防倒车保护、场景美化与全链路闭环测试（预期 38 passed）
python -m pytest -v

# 4. [默认] 全真物理自由浮动双足（freebase + AMP-RL + 纯视觉 + 纯物理）固定基准位完整演示与录屏
python -m experiments.run_single_demo --fixed-baseline --physics-mode freebase --record-video --output-dir experiments/results/freebase_demo

# 4b. 启动 MuJoCo 3D 实时交互可视化窗口观看全真物理自由浮动双足迈步搬箱全流程（支持鼠标旋转视角、--speed 倍速）
python -m experiments.run_single_demo --fixed-baseline --physics-mode freebase --viewer --speed 1.0 --hold-end -1

# 4c. 保留平面引导兼容基线演示（planar_3dof_base + 6-DOF 腿部 IK）
python -m experiments.run_single_demo --fixed-baseline --physics-mode planar --record-video --output-dir experiments/results/fixed_demo

# 5. 确定性极限边界单次自定义演示（例如最大偏航 + 横偏组合）
python -m experiments.run_single_demo --dx 0.015 --dy 0.11 --dyaw 20 --output-dir experiments/results/corner_demo

# 6. 开发扰动集（10 个边界/组合种子）试跑与自动汇总出图
python -m experiments.run_batch_trials --seeds configs/dev_seeds.yaml --output experiments/results/dev_trials.csv --evidence-root experiments/results/dev_trials_evidence --overwrite
python -m experiments.analyze_results --input experiments/results/dev_trials.csv --out-dir experiments/results/dev_report

# 7. 确定性极限边界（9 项纯物理 + 1 项 gated_weld 辅助验证）全量压测
python -m experiments.run_boundary_stress --output-dir experiments/results/boundary_stress

# 8. 正式 10 次独立扰动批跑（须先确认 configs/eval_seeds.yaml 与 A2 不重叠且 locked=true，否则触发门禁拦截）
python -m experiments.run_batch_trials --seeds configs/eval_seeds.yaml --output experiments/results/formal_trials.csv --evidence-root experiments/results/formal_trials_evidence
python -m experiments.analyze_results --input experiments/results/formal_trials.csv --out-dir experiments/results/formal_report

# 9. 1 号 Yhand Mini 表 C.1 实物数据统计与对照出图（待线下写入 20 条实测后运行）
python -m experiments.analyze_yhand --input yhand_exp/yhand_trials.csv --out-dir yhand_exp/report

# 10. 场景美化后的视觉回归评估（planar/freebase × 远/近距 × 8 个扰动位姿；WSL/Linux 需先设置 MUJOCO_GL=glfw）
python -m experiments.eval_scene_vision --output-dir experiments/results/scene_vision_eval
```

### 复位方法
- 仿真环境中每次试验前必须调用 `FactoryEnv.reset(seed, run_set)` 执行 `mj_resetData`、关节与积分器清零、辅助约束解除与视觉缓存清空，待箱体静止后记录初始位姿。

---

## 5. 合规披露（正式提交前必须据实填写）

- **数据隔离与真值用途**：正式模式（`formal_mode=True`）严禁规划器与控制器读取任何箱体真值；`debug_gt` 仅允许用于早期开发联调，评测真值仅在回合结束后用于离线误差核验。
- **第三方模型与开源资源来源**：详见 [robots/MODEL_SOURCES.md](robots/MODEL_SOURCES.md)（乐聚官方 MIT 开源 Kuavo `biped_s45`，commit `a022a9c`）。
- **抓取辅助与移动机制披露**：
  - 当前默认抓取模式：`assistance_mode: none`（纯物理抱取优先，预留 `gated_weld` 门控兜底）；在 `zarm_l7_link` / `zarm_r7_link` 装配贴合官方手部 STL 外形的左右手各 9 块 `condim="6"` 仿生刚体碰撞体（紧凑掌心、圆润掌根胶囊、食/中/无名/小指 4 根独立弯曲指胶囊、两段大拇指胶囊、紧凑手腕），并与 2×3 料格蓝箱外壁/加强圈/底板完整配置局部 `<pair>` 切向静摩擦刚度 `solreffriction="0.0015 1.0"`，配合 13° 自然内收抓姿与 `CLEAR_RACK` 胸前对称居中收臂，在无任何吸附约束下消除手部穿模并消除持箱粘性下滑。
  - 当前默认全真物理移动与平衡模式（`--physics-mode freebase`）：基于 `robots/kuavo/kuavo_s45_freebase.xml` 与官方 `policy_v45_amp.onnx`，移除一切底座平面引导约束，使用 **真实 6-DOF 自由浮动 `<freejoint/>` + 26 个鞋底地面碰撞体 + 10 处全身连杆碰撞体 + 500 Hz 纯力矩电机 PD 与双臂重力前馈补偿 + 50 Hz AMP-RL 自平衡步行（开启官方 `arm_obs_isolation: true` 手臂观测隔离 + `base_level_alpha: 0.08` 持箱平滑防抖）**，并在 `FreebaseNavigator` 中内置物理标定前馈与低频前向/侧向阻尼闭环、连续余弦平滑转向、指令斜率限幅器（Slew-Rate Limiter）、离架刹稳门禁与异常失控兜底保护；固定基准位（离线 `39.89 s`, `max_base_tilt=2.54°` / 1.0x `--viewer` `38.92 s`, `max_base_tilt=3.62°`, `lift=0.1271 m`, `oob=0.0 m`）与 `fixed` + `seed 1~9` 10 组泛化压测全部 **`10 / 10` 全 5 阶段 `SUCCESS`**（平均耗时 `42.13 s`，平均行走俯仰仅 `0.68°`、滚转标准差 `0.67°`、急刹仅 `1.4 次`）。
  - 同时保留 `planar` 兼容基线（`--physics-mode planar`，按课程总计划书 §3.3/§4.1 保留 12-DOF 真实下肢迈步 + 3-DOF 平面防倾倒引导），`dev_seeds.yaml` 10/10 与边界压测 `9/9` 均持续通过。
- **已知限制与当前实测状态**：
  - 仿真阶段全链路（M1–M5，含 12-DOF 真实双足迈步）已在固定基准位（`26.41 s`, 离架 `0.1410 m`）、开发扰动集 `configs/dev_seeds.yaml`（`10/10` 自主成功，`26.528 s ± 0.307 s`，远距视觉均值 `8.60 mm`/近距 `2.41 mm`）以及确定性极限边界 `run_boundary_stress.py`（`B01–B09` 纯物理 `9/9` + `B10 gated_weld` 抬升 `0.1443 m` 闭环验证）完成实测，详见 [结课项目报告](docs/project_report.md)；
  - 正式 10 种子集 `configs/eval_seeds.yaml`（已添加 `validate_seed_config` 锁定门禁，待与教师和 A2 组核对互不重叠后 `locked: true` 运行）与 1 号 Yhand Mini 20 次实物实验尚待线下课堂排期执行。
