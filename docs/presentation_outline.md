# A1 组结课答辩 PPT 提纲（16 页）与 Demo Day 演练脚本

> 控制总页数在 20 页以内（本稿共 16 页），单组现场展示限时 **10 分钟**（连续演示 + 扰动/异常切换 + 结果说明 + 教师提问）。

---

## 一、16 页 PPT 逐页大纲与配图指引

| 页码 | 幻灯片标题 | 核心展示要点 | 推荐配图 / 证据源 |
|---:|---|---|---|
| 1 | 封面与项目定位 | A1 组：Kuavo 视觉识别与搬运周转箱（智能产线 A→B→C 第一环）｜团队成员姓名与 M1–M5 角色 | 场景全局预览图 / 视频首帧 |
| 2 | 产线视频拆解与任务边界 | 视频六步拆解（巡检→精对准→抱抬→转运→落台→返程）｜A→B 接口约定与仿真差异对照表 | 视频动作标注截图 |
| 3 | 整体系统架构与数据隔离 | 五模块数据流图｜**核心红线**：正式模式仅接收 `camera_vision`，`gt` 严禁回传在线系统 | `project_report.md` Mermaid 架构图 |
| 4 | [M1] Kuavo 模型与产线场景 | 官方 `biped_s45`（MIT, `a022a9c`）导入｜两层料架/蓝箱/目标区/双相机布局与 `reset(seed)` | `factory_scene.xml` 渲染全景 |
| 5 | [M1/M4] 12-DOF 步态与平衡引导 | 官方 **12-DOF 腿部关节+6-DOF 解析 IK** 无打滑迈步｜防倾倒平面引导与双臂/双腿权限隔离表 | `docs/integration.md` 权限表 |
| 6 | [M2] 纯视觉定位与坐标对齐 | HSV+开闭运算掩膜 → 深度反投影 → `diag(1,-1,-1)` 转换 → 顶面最小外接矩形去 180° 歧义 | `docs/figures/fixed_recheck_overlay.png` |
| 7 | [M2] 远近双段测距误差与放置核验 | 远距均值 `8.60 mm`→近距 `2.41 mm`；`PlaceChecker` SVD 顶面倾角 + 高度 + 四角入框校验 | `docs/figures/dev_perception_errors.png` + `fixed_verify_overlay.png` |
| 8 | [M3] 站位筛查与 18 状态 FSM | 料架净空/臂展筛查、18 状态 FSM、有限重试（`perceive≤2`, `replan≤1`）与 `FAIL_SAFE` | 18 状态转移图 |
| 9 | [M4] 双臂 DLS-IK 与纯物理抓持 | `mj_jacSite` 阻尼最小二乘 IK + 五次多项式插值 + 水平参考系持箱 + `condim=6` 对称夹持 | `docs/figures/fixed_control_curves.png` |
| 10 | [M4] 门控辅助排错案例（真实联调） | 展示 `gated_weld` 锚点由 `base_link` 改为 `zarm_l7_link` 的排错前后对比（离线复核抓出虚抬） | 离线复核事件日志对比 |
| 11 | [M5] 固定基准位与开发集 10 次结果 | 固定位 `26.41 s`（`0.1410 m`）；开发集 `10/10 (100.0%)` 耗时 `26.53±0.31 s`，零越界零倾角 | `docs/figures/dev_stage_rates.png` + `dev_duration_hist.png` |
| 12 | [M5] 极限边界压测与正式 10 种子 | 纯物理 9 极限工况（`dx=±6cm`, `dy=±12cm`, `dyaw=±20°`, 组合角点）`9/9` 通过 + 正式 10 种子 **[待填入]** | 边界压测对比表 |
| 13 | [M5+全员] 1 号 Yhand Mini 实物实验 | 3 类物体×5 次 + 纸盒三指捏取对照×5 次（表 C.1 实测结果与媒体索引 **[待填入]**） | `yhand_comparison.png` + 工位实拍 |
| 14 | 工程简化披露与系统局限性 | 如实说明 3-DOF 底座、防滑掌垫、纯蓝 HSV 对光照/背景的局限及后续视觉/避障升级路径 | 合规披露汇总表 |
| 15 | 团队协作、测试与异机复现 | Git 五人分支并行经验、`30 passed` 自动化测试覆盖与 Day 19 异机复现结果 | `pytest -v` 通过截图 + 分工表 |
| 16 | 总结与答谢 | 关键技术收获与 A→B 产线衔接展望 | — |

---

## 二、Demo Day 10 分钟现场操作与口播脚本

### 0–3 分钟：连续主任务演示（M1 操作，M2/M4 随画面讲解）
- **运行命令**（可提前跑通并用 `fixed_demo/demo.mp4` 同步核对）：
  ```powershell
  D:\conda-envs\kuavo_a1\python.exe -m experiments.run_single_demo --fixed-baseline --record-video --output-dir experiments/results/live_demo
  ```
- **口播要点**：
  - `INIT → PERCEIVE_BOX`：头部云台低头，纯靠 `head_cam` 识别周转箱中心（远距误差 ~`7.6 mm`）；
  - `APPROACH_RACK → RECHECK`：平稳停靠料架前 `~0.44 m` 后二次复测（近距误差收敛至 ~`2.1 mm`）；
  - `PRE_GRASP → GRASP_CLOSE → LIFT_BOX`：五次多项式插值合拢（`~19 N` 双侧对称接触力），纯物理竖直抬离 `~14.1 cm`；
  - `CLEAR_RACK → TRANSPORT → ALIGN_PLACE → LOWER_BOX → VERIFY_RESULT → RETURN_HOME`：直退离架经中心通道转运至工作台目标框，SVD 顶面核验倾角 `0.0°`、越界 `0.0 m`，空手返回起点。

### 3–5 分钟：扰动与边界复现演示（M3 操作）
- **运行确定性极限旋转 + 偏移组合工况**（也可切换为另一组扰动或门控辅助模式展示）：
  ```powershell
  D:\conda-envs\kuavo_a1\python.exe -m experiments.run_single_demo --dx 0.015 --dy 0.11 --dyaw 20 --output-dir experiments/results/live_corner
  ```
- **口播要点**：展示系统不依赖固定箱位，能根据近距复测到的 `+20°` 偏航与 `+11 cm` 横偏实时调整站位、绕箱生成对称抓点并成功入框摆正。

### 5–7 分钟：批量统计、实物记录与工程简化（M5 主讲）
- 展示开发集 `10/10`、极限边界 `9/9` 及正式 10 种子（届时填入实际正式报表）阶段成功率图表与控制曲线；
- 展示 1 号 Yhand Mini 表 C.1 实测对比数据及失败案例；
- 主动交代工程简化（`planar_3dof_base`、`condim=6` 掌垫）与数据隔离机制（`formal_mode=True` 拦截 `debug_gt`）。

### 7–8 分钟：缓冲与备份视频切换预案
- 若现场因显卡渲染或环境延迟卡顿，立即播放预录 `experiments/results/fixed_demo/demo.mp4`（已含第三人称 + 右上角 `head_cam` 画中画与实时状态栏），同时打开 `events.json` 与 `control_curves.png` 继续完成技术答辩。

### 8–10 分钟：教师高频提问 10 问速答
1. **Q：如何证明正式模式绝对没有偷读仿真箱体真值？**  
   A：所有真值读取仅封装在 `FactoryEnv.get_ground_truth_for_eval()`；`TaskStateMachine(formal_mode=True)` 在 `step()` 入口硬检查 `detection.source == "camera_vision"`，一旦检测到 `debug_gt` 直接抛异常拒绝推进，真值只写入 `events.json` 用于回合结束后离线核验。
2. **Q：只靠偏航角拟合矩形，为什么放置核验不能直接沿用偏航算倾斜？**  
   A：箱体若单边搭在台沿或翻倒，2D 外接矩形投影会失真。`PlaceChecker` 单独提取顶面 3D 点云做 SVD 特征分解，用最小特征向量与世界系 $+Z$ 夹角测真实平面倾角，并叠加实测顶面高度检查（±4 cm）。
3. **Q：矩形对称有 180° 歧义，左右抓点会翻反吗？**  
   A：不会。`BoxDetector` 以短边作为局部 `+X_box`，通过与料架前向向量 `rack_forward_world` 点积为正锁定前向方向，从而右手坐标系下 `+Y_box` 恒为左侧、`−Y_box` 恒为右侧。
4. **Q：为什么移动过程中双臂不会僵死或丢掉箱子？**  
   A：`BaseController` 采用 100 Hz 非阻塞步进接口（无内部 `while` 循环）；持箱期间主循环每 10 ms 用当前基座真实位姿更新 `T_world_hand = T_world_base @ T_base_hand_hold` 并送入 `DualArmIK`。
5. **Q：你们的 DLS-IK 为什么选 `λ=0.05` 且单步限幅？**  
   A：靠近肩臂边界或腕部奇异位形时小阻尼既能保 `< 2.5 mm` 位置跟踪精度，又能抑制关节速率突变；叠加 `ik_step_clip_rad=0.05` 防止单拍关节大跳变拍飞箱体。
6. **Q：纯物理是如何稳稳抓起 1 kg 箱子的？没用隐藏吸附吧？**  
   A：默认 `assistance_mode="none"` 且 `box_grasp_weld` 全程处于 `active=0`（可查 `events.json` 中 `assist_events: []`）。稳定抓起靠三项设计：五次多项式平滑闭合、`grasp_squeeze_m=0.025 m` 内收产生约 `19 N` 对称法向力、以及掌心和箱面的 `condim=6`（`1.8, 0.25, 0.05`）防滑与抗扭转摩擦模型。
7. **Q：你们发现 `gated_weld` 什么隐蔽 Bug？怎么修的？**  
   A：早期把 `box_grasp_weld` 锚在高度不变的 `base_link` 上，启用后 `LIFT_BOX` 手臂抬起但箱体被锁死在原高度（`0.0002 m`）。我们在边界压测离线复核时揪出该问题，将锚点改为随臂升降的 `zarm_l7_link` 后实测离架 `0.1441 m`。
8. **Q：3-DOF 底座简化会影响实验结论吗？**  
   A：会屏蔽双足步态机身晃动对双臂持箱扰动和视觉微抖的挑战，但保留了全部真实的站位可达性约束、相机视角遮挡关系、双臂 7-DOF 逆解和物理摩擦接触。报告中已如实披露该教学简化范围。
9. **Q：如果箱子抓空或路上滑落怎么办？**  
   A：`GraspController` 实时读 `mj_contactForce` 判断左右掌力 `>= 1.0 N`；闭合未达标不许进入 `LIFT_BOX`，转运期间若出现接触丢失先停车保持 0.5 s 复核（避免瞬时微震误判），持续失联或掌间距缩至 `< 0.20 m` 则触发 `FAIL_SAFE` 停机存证。
10. **Q：如果正式 10 种子（或 A2 组换种子）有失败怎么办？**  
    A：`run_batch_trials.py` 每回合结束立刻追加写盘并保留 `fail_frame.png` 与 `events.json`，续跑强制顺延 `trial_id` 不覆盖历史失败行；所有阶段成功率与累计通过率严格按“首个实际失败阶段止步”口径计算，绝不删改失败数据。
