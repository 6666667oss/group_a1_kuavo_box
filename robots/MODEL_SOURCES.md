# 模型来源、许可证与本组修改记录

> 依据任务书 §1.2、§7.2 与课程总计划书附录 D，任何第三方模型、开源代码或自建教学简化均须在此写明来源、版本、许可证、用途及本组修改与验证范围，明确区分 **直接复用** / **修改后使用** / **本组实现**。

## 1. Kuavo 机器人模型与官方参考来源（附录 D）

| 项目 | 填写内容 |
|---|---|
| 模型名称 | 乐聚 Kuavo 人形机器人官方开源模型（`biped_s45`，双臂 7-DOF×2 + 头部 2-DOF） |
| 乐聚开源生态文档 | https://www.kdc.docs.lejurobot.com/leju_ecosystem/ |
| 官方开源仓库 | https://github.com/LejuRobotics/kuavo-ros-opensource |
| 实际采用版本 / Commit | `a022a9cbb8327d63912e01d3bc7dc68f7936b6ff`（`src/kuavo_assets/models/biped_s45`） |
| 开源许可证 | `MIT License`（全文副本见 [LICENSE.MIT](file:///C:/Users/lq/.gemini/antigravity/scratch/group_a1_kuavo_box/robots/kuavo/LICENSE.MIT)） |
| MuJoCo 文档基线 | https://mujoco.readthedocs.io/en/3.2.0/models.html （本组锁定 `mujoco==3.2.7`） |
| 使用类别 | `修改后使用`（完整保留官方上肢/双臂/头部运动学与 30 个 STL 外观网格，底座按课程总计划书 §3.3/§4.1 改写为 3-DOF 平面整体移动副） |

## 2. 本组对模型文件的修改记录

| 日期 | 修改文件 | 修改内容 | 修改原因 | 修改人 | 验证结果 |
|---|---|---|---|---|---|
| 2026-12-17 | `robots/kuavo/biped_s45_upstream.xml` & `meshes/*.STL` | 从官方仓库直接拉取原版 XML 与 30 个 STL 网格 | 作为上肢几何、惯量、关节限位与外观的官方基线 | M1 | 文件校验完整（32 个文件非空） |
| 2026-12-17 | `robots/kuavo/kuavo_s45_planar.xml` | 1. `base_link` 高度设为 `0.85 m`，采用 `base_x`, `base_y`, `base_yaw` 3-DOF 平面平衡引导防倾倒；<br>2. 恢复官方完整 **12-DOF 下肢可动关节、惯量、限位与力矩执行器**（`leg_l1..6_joint` / `leg_r1..6_joint`），增设脚底 `l_foot_sole` / `r_foot_sole` site，由 `control/gait_controller.py` 解析求解 6-DOF 腿部 IK 并实时伺服双足迈步；<br>3. 在 `zarm_l7_link` / `zarm_r7_link` 增加防滑手掌碰撞体 `left_palm_geom` / `right_palm_geom` 及内侧掌心 `ee_left` / `ee_right` site；<br>4. 在 `zhead_2_link` 挂载机载 RGB-D 相机 `head_cam`（`fovy=58°`, 基础俯角 `32°`）；<br>5. 配置位置伺服执行器 `act_*` | 实现视觉-双臂-双足交替迈步全身协调与防倾倒平衡隔离（`planar` 兼容基线） | M1 / M4 | MuJoCo 加载、6-DOF 腿部 IK 正解、双足迈步与全链路通过 |
| 2026-12-17 | `robots/kuavo/policy_v45_amp.onnx` | 从官方 `LejuRobotics/kuavo-ros-opensource` 拉取并验证官方 `kuavo_v45` AMP-RL 步行策略权重（输入 `(1, 88)`，输出 `(1, 26)`） | 作为全真物理自由浮动双足（`freebase`）50 Hz 自平衡步行/站立/转向控制器策略权重 | M4 | `onnxruntime==1.23.2` CPU 推理维度、方向响应与全闭环通过 |
| 2026-12-17 | `robots/kuavo/kuavo_s45_freebase.xml` & `scene/factory_scene_freebase.xml` | 1. 移除 `base_x/y/yaw` 平面轨道约束，恢复 **真实 6-DOF 自由浮动底座 `<freejoint name="base_freejoint"/>`**；<br>2. 将全身 28 个关节切换为 **500 Hz 纯力矩执行器**（legs 12 + arms 14 + head 2）；<br>3. 恢复每只脚 13 个（双足共 26 个）真实鞋底碰撞体（`contype=2, conaffinity=1`）并新增 **躯干、大小腿、上下臂与头部共 10 处全身刚体碰撞体**（`kuavo_body_col`, `contype=8, conaffinity=1`，无自碰撞），地面与起始料架/目标工作台全面开启 `conaffinity="15"` 实现全身+双脚与两张桌子的真实物理刚体碰撞；<br>4. 调整双掌 `kuavo_palm` 局部硅胶接触刚度（`friction="2.6 0.38 0.05"`, `solref="0.007 1.0"`, `solimp="0.98 0.995 0.0005"`）与箱体局部接触参数，保持全局 `<option timestep="0.002" solver="Newton"/>` 原生不变 | 升级为完全无轨道、脚底真实踩地、全身+双脚与两张桌子真实刚体阻挡、自主抗倾倒搬运的全真物理仿真 | M1 / M4 | 固定基准（43.46 s）与随机种子均实测 `DONE`、双桌碰撞防穿模测试通过，平均足底支反力 ~575 N，零摔倒 |

## 3. 场景资产与算法实现来源

| 资产 / 模块 | 来源 | 使用类别 | 说明 |
|---|---|---|---|
| 两层原料架、蓝箱、工作台场景 | 本组自建（`scene/factory_scene.xml`、`scene/factory_scene_freebase.xml`、`scene/env.py`） | `本组实现` | 分别对应 `configs/scene_config.yaml` 与 `configs/scene_freebase_config.yaml` |
| 全真物理 AMP-RL 步态与重力前馈控 | 基于乐聚 `AmpWalkController.cpp` 对齐移植 + 本组自建（`control/amp_rl_controller.py`） | `修改后使用` / `本组实现` | 50 Hz ONNX 推理 + 500 Hz 腿部 PD + 外部双臂 DLS-IK + `qfrc_bias` 重力前馈补偿 |
| 全真物理双足三档速度导航器 | 本组自建（`control/freebase_navigator.py`） | `本组实现` | 支持自然摆臂/空手贴胸/真持箱三档前倾偏置、速度反馈、`back_only` 与双向刹车保护 |
| 非阻塞底座移动控制（`planar` 基线） | 本组自建（`control/base_controller.py`） | `本组实现` | 支持空手/持箱速度限幅与权限隔离 |
| 任务规划与 18 状态 FSM | 本组自建（`planning/`） | `本组实现` | 含站位筛查、抓点变换、超时与数据隔离 |
| 双臂 DLS-IK 与 SE(3) 插值控制 | 本组自建（`control/`） | `本组实现` | 基于 `mujoco.mj_jacSite` 原生雅可比实现 |
| 默认物理机制与可选兜底 | 全真物理优先（`freebase` 默认 + `assistance_mode: "none"`） | `本组实现` | `freebase` 模式无任何轨道与外力作弊，纯物理足地支撑+双掌夹持；同时保留 `planar`（§3.3/§4.1 兼容基线）及可选门控 `box_grasp_weld` |
