# 场景美化与视觉回归验证报告（2026-12-18）

> 基线：`main@5bf5a7e`（33 passed）｜本地分支：`feat/scene-beautify`
> 运行环境：WSL2 Ubuntu 22.04 + Python 3.10.12 + MuJoCo 3.2.7 + NumPy 1.26.4 + OpenCV 4.10.0.84 + ONNX Runtime 1.23.2；`MUJOCO_GL=glfw`（WSLg）

## 1. 改动内容

### 1.1 蓝色周转箱：从实心方块升级为 2×3 料格注塑箱

修改文件：[scene/factory_scene_freebase.xml](../scene/factory_scene_freebase.xml)、[scene/factory_scene.xml](../scene/factory_scene.xml)、[configs/scene_freebase_config.yaml](../configs/scene_freebase_config.yaml)、[configs/scene_config.yaml](../configs/scene_config.yaml)。

- 外廓严格保持 `0.24(X) × 0.34(Y) × 0.18(Z) m`，`<inertial>` 显式保持 `1.0 kg` 与实心基线相同的转动惯量 `[0.0123333, 0.0075, 0.0144333]`，不改变抓取/抬升动力学基线。
- 结构：底板（`blue_box_geom`）+ 四周 12 mm 外壁（4 件）+ 22 mm 顶部加强圈（4 件）+ 1 块纵向隔板 + 2 块横向隔板（3 件），形成 **2×3 = 6 个真实空腔料格**。共 12 个结构碰撞体，全部使用原 `blue_box` 的碰撞参数（`contype=4, conaffinity=5, condim=6`）。
- 两个场景的 `robot_model.box_geoms` 已从 1 个更新为 12 个结构 geom；`GraspController` 的手掌接触力、`table_support_force_n` 与离线接触统计会覆盖所有壁面/隔板/底板。
- 纯视觉细节（`contype=0, conaffinity=0`，不参与物理）：深蓝内衬、外侧加强筋、把手槽、白色标签与橙色标签带等 19 个 geom。`blue_box` 共 31 个 geom（12 碰撞 + 19 视觉）。
- 视觉算法无需修改：顶面检测仍取 `z_top` 98 百分位 ±15 mm，加强圈顶面 `z=+0.09` 与隔板顶面 `z=+0.078` 均落在带内，`minAreaRect` 仍由外圈加强圈确定完整外廓与中心；深色内衬位于更低处，不参与顶面拟合。
- 合并兼容（rebase 到 `main@9fb72c4`）：新版手部掌根会落在 22 mm 顶圈内沿，料格箱使持箱离架时的横向动力学与实心箱略有差异。`FreebaseNavigator` 的 `back_only` 分支已改为仅在目标仍位于机体后方（`ex_b < 0`）时纯倒退；越过目标后转为普通导航，转向并回收侧向误差，避免在目标后方持续后溜至 `CLEAR_RACK` 超时。场景几何、质量、惯量、碰撞体与图示均保持不变。

![美化后的 2×3 料格箱近景](figures/scene_beautify_crate_close.png)

### 1.2 厂房与产线装饰（纯视觉，零碰撞）

新增共享装饰文件 [scene/factory_decor.xml](../scene/factory_decor.xml)（87 个 geom，全部 `contype=0 conaffinity=0`），由 planar 与 freebase 两个场景共同 include：

- 厂房：四面墙（浅灰工业墙板纹理）、深灰墙裙、琥珀色腰线、钢结构立柱。
- 墙面标识：「A1 智能上料单元」「B → C 输送线」；原料架、检测上料台各有小标识牌。
- 地面：料架/工作台四周黄黑警示边界、AGV 引导虚线。
- 背景输送线：机架、皮带、9 个滚筒、支腿、3 个纸箱/周转盒。
- 原料架：下层 3 个彩色料盒（橙/灰/绿）与标签、前后左右斜撑、立柱护角、前缘警示条。
- 工作台：下方抽屉柜（3 个抽屉 + 把手）、台角控制盒（绿色指示灯 + 红色急停）、台沿标识牌。

新增自生成纹理目录 [scene/assets](../scene/assets)：`wall_panel.png`、`hazard_stripe.png`、`sign_a1_cell.png`、`sign_conveyor.png`、`sign_rack.png`、`sign_bench.png`，生成脚本为 `scene/assets/generate_assets.py`（无第三方素材）。墙板/标识/警示条使用 `geom type="plane"` + `xyaxes` 显式指定朝向，避免 MuJoCo 对薄 box 的 2D cube mapping 只采样到纹理窄带。

![美化后默认第三人称视角](figures/scene_beautify_after.png)
![美化前默认第三人称视角（对照）](figures/scene_beautify_before.png)

## 2. 可运行性与测试

| 阶段 | 命令 | 结果 |
|---|---|---|
| 改动前基线 | `MUJOCO_GL=glfw ../.venv/bin/python -m pytest -q` | **33 passed**，73.34 s |
| 改动后全量 | 同上 | **35 passed**，111.73 s（新增 2 项场景回归测试） |
| rebase 合并 `9fb72c4` 后全量 | 同上 | **37 passed**，104.69 s（含新版手部抓取与防倒车回归） |
| 场景回归新增 | `pytest -q tests/test_scene_beautify.py` | 2 passed：料格箱结构/质量/惯量/装饰零碰撞；freebase 远/近 8 工况视觉精度 |

新增测试文件：[tests/test_scene_beautify.py](../tests/test_scene_beautify.py)、视觉评估脚本：[experiments/eval_scene_vision.py](../experiments/eval_scene_vision.py)。

### 2.1 端到端实跑（固定基准位，freebase，纯视觉 + 纯物理）

命令：

```bash
MUJOCO_GL=glfw ../.venv/bin/python -m experiments.run_single_demo \
  --fixed-baseline --physics-mode freebase --record-video \
  --output-dir experiments/results/scene_beautify_demo
```

结果（[events.json](../docs/scene_beautify_demo_events.json)）：

| 指标 | 改动前基线 | 美化后本次 |
|---|---:|---:|
| 终态 / 五阶段 | DONE / 全 SUCCESS | DONE / 全 SUCCESS |
| 仿真耗时 | 55.26 s | 51.20 s |
| 最大离架高度 | 0.1624 m | 0.1624 m |
| 放置真值入框 / 越界 / 倾角 | True / 0.0 m / 0.0° | True / 0.0 m / 0.0° |
| 返程位置误差 / 偏航误差 | 0.0695 m / 2.459° | 0.0697 m / 2.659° |
| 远距 / 近距视觉中心误差 | 7.27 mm / 1.43 mm | 7.24 mm / 1.44 mm |
| 最低躯干高度 / 最大倾角 | 0.8298 m / 9.47° | 0.8458 m / 10.08° |
| 平均足底支反力 | 575.0 N | 574.7 N |

> 单次运行耗时存在波动，不将 55.26→51.20 s 解读为加速收益；只说明美化后闭环仍可完整跑通。原始数据、轨迹与录屏位于 `experiments/results/scene_beautify_demo/`（被 `.gitignore` 排除）：`demo.mp4`（640×480、25 fps、1281 帧、13.2 MB，可读）、`trajectory.csv`、`control_curves.png`、`frames/`、`events.json`。

![美化后固定基准闭环控制曲线](figures/scene_beautify_control_curves.png)
![美化后端到端演示最后一帧（SAFE_POSTURE，箱已放上工作台，随后进入 DONE）](figures/scene_beautify_demo_end.png)

### 2.2 视觉回归评估（美化后的场景）

命令：

```bash
MUJOCO_GL=glfw ../.venv/bin/python -m experiments.eval_scene_vision \
  --output-dir experiments/results/scene_vision_eval
```

范围：planar/freebase 两种场景 × 远/近距 × 8 个扰动位姿（含 ±0.10 m 横偏、±18° 偏航与安全区极限 `(±0.06 m, ±0.12 m, ±20°)`），共 32 工况，**32/32 有效**。原始逐工况 CSV 与 summary 见 [scene_beautify_vision_cases.csv](../docs/scene_beautify_vision_cases.csv)、[scene_beautify_vision_summary.json](../docs/scene_beautify_vision_summary.json)。

| 场景 / 视角 | 有效 | 中心误差均值 / 最大 (mm) | 偏航误差均值 / 最大 (°) | 左抓点误差均值 / 最大 (mm) | 右抓点误差均值 / 最大 (mm) | 置信度最小 |
|---|---:|---:|---:|---:|---:|---:|
| planar 远距 | 8/8 | 7.666 / 8.624 | 0.004 / 0.009 | 7.662 / 8.637 | 7.670 / 8.611 | 0.930 |
| planar 近距 | 8/8 | 2.453 / 2.788 | 0.004 / 0.009 | 2.450 / 2.777 | 2.456 / 2.798 | 0.969 |
| **freebase 远距** | **8/8** | **7.138 / 8.304** | **0.004 / 0.009** | **7.135 / 8.315** | **7.142 / 8.294** | **0.933** |
| **freebase 近距** | **8/8** | **2.208 / 2.397** | **0.015 / 0.092** | **2.234 / 2.383** | **2.181 / 2.411** | **0.972** |

- 既有验收线：中心误差均值 ≤15 mm、最大 ≤20 mm、抓点误差 ≤25 mm，全部满足；偏航最大 0.092°。
- 与旧 `planar` 开发集记录（远距均值 8.60 mm、近距 2.41 mm）相比，本次改动后没有退化，量级一致。
- `eval_scene_vision` 固定基准工况叠图（单帧静止场景、与实际整段 demo 的逐帧误差口径略有差异）：远距中心误差 6.40 mm，近距中心误差 2.25 mm、左右抓点 2.25/2.25 mm。

![freebase 美化后近距视觉叠图（料格箱 + PRED/GT + 左右抓点）](figures/scene_beautify_vision_near_overlay.png)
![freebase 美化后远距视觉叠图](figures/scene_beautify_vision_far_overlay.png)
![美化后放置复核叠图（VERIFY passed=True）](figures/scene_beautify_verify_overlay.png)

## 3. 说明与遗留

- 本次场景装饰件全部非碰撞；若后续想让墙/围栏真实阻挡机器人，需要单独增加碰撞并重新测试，不在本次范围。
- 料格箱为 12 个 box geom 组合的注塑箱造型（非扫描网格）；外廓、质量、惯量与抓取接触基线保持不变。
- `experiments/results/` 与 `*.mp4` 仍被 `.gitignore` 排除：录屏和原始轨迹只保存在本机工作区；可复核的精选截图、summary、CSV 与 events 已复制到 `docs/`。
- 仓库旧文档 [docs/project_report.md](project_report.md) 的正文仍以旧 `planar` 基线为主，尚未全面改写；本报告记录的是最新场景改动与实测。`README.md` 已更新目录、测试数（35）与场景说明。
- 之前已发现但本次未改的遗留：`run_batch_trials.py` / `run_boundary_stress.py` 默认仍用 planar 配置；正式 10 种子与 Yhand 实物实验仍待线下完成。
