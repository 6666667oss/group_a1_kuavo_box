# Day 19 异机复现核查表与个人分工核查表

---

## 一、Day 19 异机全链路复现检查单（按顺序勾签）

> **执行人要求**：M5 与另一名成员在另一台未曾开发过的机器上仅按 `README.md` 与本检查单执行，单独存放复现结果并记录实测结果。

| 序号 | 检查项目 | 标准操作命令 / 校验动作 | 预期输出 | 实测通过 (`[ ]`) | 复现人 / 日期 |
|---:|---|---|---|---|---|
| 1 | 干净克隆仓库 | `git clone https://github.com/6666667oss/group_a1_kuavo_box.git` | 含 `robots/kuavo/` 30 个 STL、配置与源码 | `[ ]` | |
| 2 | 安装依赖锁定环境 | `conda create -n kuavo_a1 python=3.10 -y` → `pip install -r requirements.txt` | 无编译/版本冲突 | `[ ]` | |
| 3 | 静态语法与单元测试 | `python -m compileall -q .`；`python -m pytest -v` | 全部测试通过（`27 passed, 0 failed`） | `[ ]` | |
| 4 | 固定基准位单次录屏 | `python -m experiments.run_single_demo --fixed-baseline --record-video --output-dir experiments/results/repro_fixed` | `state=DONE`, 生成 `demo.mp4`、`events.json`、`control_curves.png` | `[ ]` | |
| 5 | 极限扰动单次复现 | `python -m experiments.run_single_demo --dx 0.015 --dy 0.11 --dyaw 20 --output-dir experiments/results/repro_corner` | `state=DONE`, `place_gt_oob_m == 0.0` | `[ ]` | |
| 6 | 正式种子门禁检验 | `python -m experiments.run_batch_trials --seeds configs/eval_seeds.yaml` | 若 `locked: false` 须主动抛出拦截错误 | `[ ]` | |
| 7 | 批量实验与统计出图 | 运行 `configs/dev_seeds.yaml`（或已锁定 `eval_seeds.yaml`）并用 `analyze_results.py` 导出报告 | 输出完整表 B.1、`summary.md` 与 4 张分析图 | `[ ]` | |
| 8 | 复位方法确认 | 检查两回合连续运行间 `FactoryEnv.reset` 调用 `mj_resetData` 与约束清零 | 回合间无状态泄漏 | `[ ]` | |

---

## 二、五人个人分工核查表（答辩必查，填报后签字）

| 角色 | 成员姓名（必填） | 主责文件路径 | 参与联调日期 | 解决的关键问题与实测结果 | 现场答辩职责 |
|---|---|---|---|---|---|
| **M1 场景与模型** | | `scene/factory_scene.xml`, `scene/env.py`, `robots/kuavo/`, `control/base_controller.py` | | 导入乐聚 `biped_s45`、解决 `condim=6` 防滑掌垫配置、修复 `BaseController.get_status` 停机 `reached` 误报、新增 `custom_offset` 安全校验 | 现场启动仿真并演示 `reset` 边界隔离、说明模型简化与移动隔离 |
| **M2 视觉感知** | | `perception/camera_utils.py`, `perception/box_detector.py`, `perception/place_checker.py` | | 解决 MuJoCo↔OpenCV 坐标系对齐、去 180° 歧义及放置后独立 SVD 顶面倾角核验；实现远距均值 `7.51 mm`、近距 `2.21 mm` 精定位 | 现场打开叠图与掩膜，解释反投影公式与抓点误差计算 |
| **M3 任务规划** | | `planning/stand_planner.py`, `planning/grasp_points.py`, `planning/state_machine.py` | | 实现 18 状态 FSM、真值门禁拦截、`RELEASE_RETREAT` 先撤臂再退底盘逻辑与 `LOWER_BOX` 400 ms 承重防误触 | 现场切换 `--dx/--dy/--dyaw` 触发扰动与重试/超时失败演示 |
| **M4 运动与控制** | | `control/dual_arm_ik.py`, `control/trajectory.py`, `control/grasp_controller.py` | | 基于 `mj_jacSite` 解决 7-DOF 双臂 DLS-IK 与五次平滑闭合、修复 `gated_weld` 锚点从 `base_link` 改绑 `zarm_l7_link` 使其随臂抬升 | 展示控制曲线图并解释夹持力稳定条件与辅助边界 |
| **M5 集成与实验** | | `interfaces.py`, `experiments/*`, `yhand_exp/*`, `docs/*`, `tests/test_full_e2e.py` | | 搭建 `run_episode` 闭环执行器与离线 5 阶段严核、正式集锁定门禁、边界压测与 `analyze_yhand` 脚本并统稿全部交付报告 | 主持整体演示、汇报 10 次随机实验与 20 次实物对照结论 |

---

## 三、全员 60 秒核心数据流口述速查卡（要求人人能顺畅讲完）

> **标准路径（从相机像素到箱体稳落工作台）**：  
> 1. **采图与反投影（M1→M2）**：`FactoryEnv.get_camera("head_cam")` 输出同步 `640×480` RGB 图像与光轴深度图及相机外参 `(R_world_cam, t_world_cam)`；`BoxDetector` 先做蓝色 HSV 分割及最大连通域掩膜，再用针孔内参反投影到 OpenCV 光学系，经 `diag(1,-1,-1)` 对齐 MuJoCo 相机系并变换到 `world` 系。  
> 2. **抓点与站位（M2→M3）**：从 `world` 系箱顶点云拟合最小外接矩形，利用料架前向消除 180° 歧义后输出 `BoxDetection(source="camera_vision")`；`StandPlanner` 据此在料架前 `0.42–0.50 m` 筛选合法站位，由 `TaskStateMachine` 驱动到达料架并近距复测再更新左右预抱点 `DualArmTargets`。  
> 3. **双臂闭合、转运与核验（M3→M4→M5）**：`DualArmTrajectory` 五次插值生成平滑末端轨迹，`DualArmIK` 迭代求解双臂 7-DOF 关节角；`GraspController` 读 `mj_contactForce` 确认双掌稳定接触后竖直抬箱并锁存相对底座水平位姿转运至工作台；落台承重先撤臂再后退，`PlaceChecker` 用相机 SVD 核验顶面倾角 `< 10°` 且四角入框后返程归位，`runner.py` 独立比对真值写盘表 B.1 与 `events.json`。
