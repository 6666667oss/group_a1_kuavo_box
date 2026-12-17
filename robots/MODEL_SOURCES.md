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
| 2026-12-17 | `robots/kuavo/kuavo_s45_planar.xml` | 1. `base_link` 高度设为 `0.85 m`，采用 `base_x`, `base_y`, `base_yaw` 3-DOF 平面平衡引导防倾倒；<br>2. 恢复官方完整 **12-DOF 下肢可动关节、惯量、限位与力矩执行器**（`leg_l1..6_joint` / `leg_r1..6_joint`），增设脚底 `l_foot_sole` / `r_foot_sole` site，由 `control/gait_controller.py` 解析求解 6-DOF 腿部 IK 并实时伺服双足迈步；<br>3. 在 `zarm_l7_link` / `zarm_r7_link` 增加防滑手掌碰撞体 `left_palm_geom` / `right_palm_geom` 及内侧掌心 `ee_left` / `ee_right` site；<br>4. 在 `zhead_2_link` 挂载机载 RGB-D 相机 `head_cam`（`fovy=58°`, 基础俯角 `32°`）；<br>5. 配置位置伺服执行器 `act_*` | 实现视觉-双臂-双足交替迈步全身协调与防倾倒平衡隔离 | M1 / M4 | MuJoCo 加载、6-DOF 腿部 IK 正解、双足迈步与全链路通过 |

## 3. 场景资产与算法实现来源

| 资产 / 模块 | 来源 | 使用类别 | 说明 |
|---|---|---|---|
| 两层原料架、蓝箱、工作台场景 | 本组自建（`scene/factory_scene.xml`、`scene/env.py`） | `本组实现` | 参数记录于 `configs/scene_config.yaml` |
| 非阻塞底座移动控制 | 本组自建（`control/base_controller.py`） | `本组实现` | 支持空手/持箱速度限幅与权限隔离 |
| 任务规划与 18 状态 FSM | 本组自建（`planning/`） | `本组实现` | 含站位筛查、抓点变换、超时与数据隔离 |
| 双臂 DLS-IK 与 SE(3) 插值控制 | 本组自建（`control/`） | `本组实现` | 基于 `mujoco.mj_jacSite` 原生雅可比实现 |
| 底座防倾倒引导 / 门控 `weld` 兜底 | 依据课程计划书 §3.3、§4.1 允许的教学简化 | `本组实现` | 保留完整 12-DOF 双足步态 IK 控制，仅以 3-DOF 平面引导替代无约束自由浮动 ZMP 平衡；默认纯物理抓取（`assistance_mode: "none"`），`box_grasp_weld` 仅作可选门控兜底 |
