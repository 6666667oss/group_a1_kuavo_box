# A1 组联调记录、锁定契约与自检表

> 由 M5 持续维护，结合《三周结课团队项目完整安排计划书》逐项注明版本、锁定契约、联调结论和课堂检查自查状态。

---

## 1. 自定技术基线与资源确认（已定标准）

| 事项 | 负责人 | 确定方案 / 版本 | 验证人 | 状态 | 备注 |
|---|---|---|---|---|---|
| 运行环境与依赖 | 全员 | Python 3.10 + `mujoco==3.2.7` + `numpy==1.26.4` + `opencv-python==4.10.0.84` + `PyYAML==6.0.2` + `matplotlib==3.9.2` + `pytest==8.3.4` + `onnxruntime==1.23.2` | M5 | `[x]` | 已写入 `requirements.txt` |
| Kuavo 官方模型与 RL 策略拉取 | M1/M4 | 从 `LejuRobotics/kuavo-ros-opensource`（MIT, `a022a9c`）导入 `biped_s45` 30 个 STL、XML 与 `kuavo_v45` 官方 `policy_v45_amp.onnx` | M1/M4 | `[x]` | 支持全真物理 `freebase` 与兼容 `planar` 双模式 |
| 移动、步态与双臂隔离 | M1、M4 | **默认全真物理 `freebase_amp_rl`**：`<freejoint/>` + 26 鞋底地面接触 + 50 Hz ONNX AMP-RL 下肢自主平衡步行 + 500 Hz 力矩 PD 与双臂 `qfrc_bias` 重力前馈 + `FreebaseNavigator` 三档偏置/两段空地端臂/贴胸搬运/外展撤臂；同时保留 `planar_3dof_base` 兼容基线 | M1/M4 | `[x]` | 纯视觉 + 纯物理全 18 状态通过，32 passed |
| 抓取辅助兜底策略 | M4 | **纯物理抱取优先**（`assistance_mode: "none"`），预留**门控 `weld`**（`gated_weld`，须先满足双侧稳定接触且落台承重后解除） | M4 | `[x]` | 符合总计划书 §3.3 辅助披露规范 |
| 两组协调 | M5 | 确认 A1/A2 正式 10 种子不重叠；预约 1 号 Yhand Mini 时段 | M5 | `[ ]` | 待与 A2 组对齐 |

---

## 2. 关节控制权限划分表（M1 ↔ M4 严格隔离）

| 控制对象 | 所属模块 | 允许写入的执行器 / 关节 | 禁止写入方 |
|---|---|---|---|
| 平面整体移动底座 | M1 (`control/base_controller.py`) | `base_x`, `base_y`, `base_yaw`（防倾倒引导） | M4 严禁写入 |
| 下肢双足步态 | M1 / M4 (`control/gait_controller.py`) | `leg_l1..6_joint` & `leg_r1..6_joint`（12-DOF 腿部执行器） | 双臂模块严禁写入 |
| 左臂与左掌末端 | M4 (`control/dual_arm_ik.py` + `grasp_controller.py`) | `left_arm_*`（7-DOF 或实际 MJCF 左臂关节） | M1 严禁覆盖 |
| 右臂与右掌末端 | M4 (`control/dual_arm_ik.py` + `grasp_controller.py`) | `right_arm_*`（7-DOF 或实际 MJCF 右臂关节） | M1 严禁覆盖 |

---

## 3. 已锁定的局部坐标系契约（M1/M2/M3/M4 统一）

已在 [configs/scene_config.yaml](../configs/scene_config.yaml) 中锁定：

1. **箱体局部坐标系（`box`）**：
   - `+X_box`：短边方向朝前（深度 `W = 0.24 m`，默认朝向料架外/工作台方向）；
   - `+Y_box`：长边方向朝左（跨度 `L = 0.34 m`，用于左右手对称夹持 `±Y` 两侧面）；
   - `+Z_box`：竖直向上（高度 `H = 0.18 m`，顶面法向）。
2. **左右手末端 Site 坐标系（`ee_left`, `ee_right`）**：
   - 右手系，与箱体局部系保持同一旋转基准下：
     - `+X_ee`：指尖朝前；
     - `+Z_ee`：掌沿竖直向上；
     - **`ee_left` 掌心法向 = `-Y_ee`**（左手在箱体 `+Y` 侧，掌心朝 `-Y` 压向箱面）；
     - **`ee_right` 掌心法向 = `+Y_ee`**（右手在箱体 `-Y` 侧，掌心朝 `+Y` 压向箱面）。
3. **相机坐标系对齐**：
   - MuJoCo 相机系 `(+X 右, +Y 上, -Z 前)` ↔ OpenCV 光学系 `(+X 右, +Y 下, +Z 前)`，转换矩阵 `diag(1, -1, -1)`。

---

## 4. 课程计划书 §6.2 每周课堂检查自检表

- **第一周闸门 1**：
  - [x] 机器人是否已加载并能运动？（已接入 `biped_s45` 与 `BaseController` 非阻塞驱动）
  - [x] 相机看到了什么？识别结果如何变成机器人坐标？（`head_cam` + `aux_rack_cam` HSV 分割与反投影已通过精度测试）
  - [x] 如果官方模型与视频整机有差异，差异在哪里？（详见 `docs/project_report.md` §1.2 与 `robots/MODEL_SOURCES.md`）
- **第二周闸门 2**：
  - [x] 目标位置来自视觉还是仿真真值？（`TaskStateMachine(formal_mode=True)` 硬拒绝 `debug_gt`）
  - [x] 任务在哪个状态失败？夹爪/双手闭合后物体为何没有随动？（已完成无辅助纯物理抓抬并修复 `gated_weld` 锚点至 `zarm_l7_link`）
  - [ ] 同题两组（A1/A2）是否各自独立完成了完整链路？（待课堂现场核对）
- **第三周闸门 3**：
  - [x] 成功是否只在固定位置成立？10 次试验中最常见的失败是什么？（开发集 `10/10` + 极限边界 `9/9` 已验，待补充正式 10 种子集数据）
  - [x] 哪些工程简化（如 3-DOF 整体移动、门控 `weld`）影响了结论？（已在 `README.md` 与 `docs/project_report.md` 如实披露）
  - [ ] 每名成员是否都能打开本人文件并解释从相机到落台的完整数据流？（见 `docs/repro_checklist.md` 待演练签字）

---

## 5. 每日联调日志

| 日期 | 联调参与人 | 联调内容与命令 | 当前结论 | 阻塞问题与次日动作 |
|---|---|---|---|---|
| Day 1 | 全员 | 建仓、分工确认、5 个模块分支初始化 | 仓库骨架与远端分支已就绪 | 锁定运行环境并启动 M3/M4 模块实现 |
| Day 1+ | M3 / M4 / M5 | 锁定 `Python 3.10 + MuJoCo 3.2.7`、局部坐标系契约、完成 M3 规划状态机与 M4 双臂 DLS-IK/抓持控制并跑通 MuJoCo 抱抬闭环测试 | 契约、M3、M4 及联调闭环测试已通过 | M1 拉取 Kuavo 官方模型接入 `scene/`，M2 推进视觉感知实现 |
| 2026-12-17 | M1 / M2 / M5 | 接入 Kuavo `biped_s45` 场景与 `FactoryEnv`/`BaseController`，完成 `BoxDetector`/`PlaceChecker` 与 M5 全链路闭环执行器；实测 `head_cam` 远距中心误差均值 `7.38 mm`、近距 `2.51 mm`；固定基准位纯视觉纯物理全 18 状态 `DONE`（耗时 `27.18 s`，离架 `0.141 m`）；开发扰动集 `dev_seeds.yaml` 10/10 自主成功（耗时 `27.29 s ± 0.31 s`）；`pytest -v` 22/22 全过 | 仿真全链路（M1–M5）已彻底打通并锁定基线 | 待 M5 与教师/A2 组核对正式 10 种子后解锁批跑，并按课堂排期完成 1 号 Yhand Mini 20 次实物抓放实验 |
| `2026-12-17 (Biped Gait)` | M1 / M4 / M5 | 恢复官方 **12-DOF 下肢可动关节与力矩执行器**，新增 `control/gait_controller.py` 实现 6-DOF 腿部解析 IK 与无打滑交替双足步态规划（commit `b4a2845`）；新增 `test_gait_control.py` 并通过全量 `30 passed`；回归实测固定位（`26.41 s`, `lift=0.1410 m`）、开发集（`10/10`, `26.528±0.307 s`, 远距 `8.60 mm`/近距 `2.41 mm`）与极限边界 `B01–B09`（`9/9`）+ `B10 gated_weld`（`lift=0.1443 m`） | 视觉+双臂+双腿12-DOF协调全链路已验证 | 升级至无轨道全真物理自由浮动底座 + AMP-RL |
| `2026-12-17 (Freebase AMP-RL)` | M1 / M4 / M5 | 引入官方 `policy_v45_amp.onnx` 与 `kuavo_s45_freebase.xml`（6-DOF `<freejoint/>` + 28 纯力矩电机 + 26 鞋底地面碰撞 + `qfrc_bias` 双臂重力前馈），实现 `KuavoAmpRLController` 与 `FreebaseNavigator`（滞回消死锁、三档偏置、两段端臂、贴胸搬运、外展撤臂与双向防前冲刹停）；全量 `pytest` 增至 **`32 passed`**；实测 `--fixed-baseline`（`49.98 s`, `lift=0.1668 m`, `oob=0.0 m`, `fz=575.6 N`）、`--seed 1`（`51.35 s`, `lift=0.1607 m`, `oob=0.0 m`, `fz=575.6 N`）与 `--seed 2`（`56.40 s`, `lift=0.1619 m`, `oob=0.0 m`, `fz=574.5 N`）全部 `DONE` 且 5 阶段全 `SUCCESS` | 全真物理自由浮动双足自主平衡搬运全链路闭环已打通 | 待线下确认 `eval_seeds.yaml` 与执行 Yhand Mini 实物实验 |
| `2026-12-18 (场景美化)` | M1 / M2 / M4 / M5 | 蓝色周转箱由实心方块升级为 2×3 六料格注塑箱（12 个结构碰撞体全部纳入 `box_geoms`，外廓/1.0 kg/惯量不变）；新增 `scene/factory_decor.xml` 与 `scene/assets/` 纯视觉厂房/输送线/标识（87 个 geom，全部 `contype=0`）；新增 `tests/test_scene_beautify.py` 与 `experiments/eval_scene_vision.py`。rebase `9fb72c4` 后修复 `back_only` 越过目标仍纯倒退导致 `CLEAR_RACK` 超时的问题，合并后全量 **37 passed**；freebase 固定基准带录屏实跑 `DONE`（51.20 s，五阶段全 `SUCCESS`，`lift=0.1624 m`，远/近视觉误差 7.24/1.44 mm，`demo.mp4` 1281 帧可读）；视觉回归 32/32 有效（freebase 远距均值 7.138 mm、近距 2.208 mm） | 场景观感与料格细节完成，视觉/物理/抓取链路无回归 | 录屏与原始轨迹在 `experiments/results/scene_beautify_demo/`（gitignore）；后续可将美化后的 freebase 设为批跑默认 |
