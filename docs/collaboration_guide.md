# A1 组五人分块并行开发与协作指南

## 1. 模块分块评估结论

本项目的 5 个模块**可以分块并行开发**，采用 **“契约先行 + 4 线独立并行 + 1 组核心结对”** 模式：

### 4 条可高度独立并行的任务线
1. **1 号 Yhand Mini 实物实验（占 10 分）**：与 MuJoCo 仿真零代码耦合，只需按与 A2 组错峰预约的时段推进，填好 [yhand_exp/yhand_trials.csv](../yhand_exp/yhand_trials.csv) 与 [yhand_exp/media_index.md](../yhand_exp/media_index.md)。
2. **模块二：视觉感知（M2，`feat/m2-perception`）**：在锁定相机内参、分辨率（`640×480`）与 `BoxDetection` 接口后，可用单箱测试帧独立开发 HSV 分割、深度反投影与顶面外接矩形拟合。
3. **模块三：任务规划与状态机（M3，`feat/m3-planning-fsm`）**：基于 `interfaces.py` 与 Mock 数据独立开发站位筛选、抓点生成、18 状态 FSM、超时退出和 `camera_vision` 门禁测试。
4. **模块五：批跑与统计（M5，`feat/m5-experiments-yhand`）**：提前完成逐回合写盘（`run_batch_trials.py`）和按 §3.5 A 口径自动统计的 `analyze_results.py`。

### 1 组必须结对的关键路径（M1 ↔ M4）
- **模块一（`scene/` + `control/base_controller.py`）与模块四（`control/dual_arm_ik.py` + `grasp_controller.py`）**共享同一个物理实例和执行器数组：
  - Day 1–5 必须结对先打通：**模型加载 → 锁定关节写入权限 → 空手行走/转弯时双臂保持 → 固定位抱抬 12 cm**。

---

## 2. 分支与提交流程

1. **每人仅在自己的对应分支开发**：
   - M1：`feat/m1-scene-model`
   - M2：`feat/m2-perception`
   - M3：`feat/m3-planning-fsm`
   - M4：`feat/m4-dual-arm-control`
   - M5：`feat/m5-experiments-yhand`
2. **共享契约变更规则**：修改 `interfaces.py` 或 `configs/*.yaml` 中的字段名/单位前，必须通知全员并先合入 `main`，再由各分支 `rebase` 或 `merge main`。
3. **两次合流里程碑**：
   - **合流 1（Day 5–6）**：`M1 + M4 + M3` 先以 `debug_gt` 模式打通固定箱位全流程（排查物理、IK、碰撞和状态机逻辑）。
   - **合流 2（Day 10–11）**：接入 `M2` 真实视觉检测并开启 `formal_mode=True` 数据隔离门禁。

---

## 3. 个人分工核查表（答辩必查，随开发持续更新）

| 成员 | 姓名 | 角色 | 主责文件路径 | 参与联调日期 | 处理的关键问题与验证结果 | 现场答辩职责 |
|---|---|---|---|---|---|---|
| M1 | 待填 | 场景与模型 | `scene/`, `robots/`, `control/base_controller.py` | 待填 | 待填 | 启动场景、说明模型与移动方式 |
| M2 | 待填 | 视觉感知 | `perception/` | 待填 | 待填 | 展示识别叠图、解释坐标转换 |
| M3 | 待填 | 任务规划 | `planning/` | 待填 | 待填 | 触发扰动演示、说明失败恢复 |
| M4 | 待填 | 运动与控制 | `control/`（IK/插值/抓持） | 待填 | 待填 | 说明双臂同步、释放与辅助边界 |
| M5 | 待填 | 集成与实验 | `interfaces.py`, `experiments/`, `yhand_exp/`, `docs/` | 待填 | 待填 | 主持演示、解释统计与失败证据 |
