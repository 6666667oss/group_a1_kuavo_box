# A1 组｜Kuavo 人形机器人搬箱仿真交付说明

**答辩建议**　沿用原 PPT 和 MuJoCo 界面，增加一次“持箱途中收到占用通知，自主改派”的演示。三色选箱、箱沿测量和指垫测力可留作追问演示。组员可按需启用，无需改动原配置。

| 交付项 | 版本与范围 |
|---|---|
| 代码 | [feat/task-level-decision](https://github.com/6666667oss/group_a1_kuavo_box/tree/feat/task-level-decision) · [功能提交 aaaef66](https://github.com/6666667oss/group_a1_kuavo_box/commit/aaaef66945284c7c4b152c3abeb0c1f01ca77ab2) |
| 对比基线 | 三层货架分支 `fix/high-tier-forearm-clearance` 的 `7a55538`。本次独立交付，未合入 `main` |
| 工位布局 | ST-01 位于传送带左端 (-1.60, -3.80) m，ST-02 位于右端 (4.16, -3.80) m。两张工作台关于 x = 1.28 m 对称，机器人均从北侧靠台 |
| 保留内容 | 默认控制参数、步态策略、三层抓取、A* 路径规划、MPPI 局部避障、原生界面和答辩 PPT |
| 配套资料 | [原项目运行手册](README.md) · [功能取舍、算法与实验细节](docs/decision.md) · [半程工单](configs/brain_dispatch.yaml) · [三箱清单](configs/inspection_bins.yaml) |

## 1. 获取代码与准备环境

已有本分支和原运行环境的同学可直接跳到第 2 节。首次接手建议在新目录拉取，避免影响已准备好的答辩版本。以下命令适用于 Windows PowerShell 和 Conda。

```powershell
git clone --branch feat/task-level-decision --single-branch https://github.com/6666667oss/group_a1_kuavo_box.git kuavo_a1_decision
Set-Location kuavo_a1_decision
conda create -n kuavo_a1_decision python=3.10 pip -y
conda activate kuavo_a1_decision
python -m pip install -r requirements.txt
python -m experiments.run_single_demo --help
```

在仓库根目录运行。帮助中应列出 `--brain`、`--mission` 和 `--dashboard`。本机验证环境为 Python 3.10.19、MuJoCo 3.2.7、NumPy 1.26.4。步态模型已随仓库提供，仿真和决策均在本机运行。

## 2. 答辩怎么演示

### 首选 · 原窗口展示自动改派

```powershell
python -m experiments.run_single_demo --fixed-baseline --viewer --mission configs/brain_dispatch.yaml --output-dir experiments/results/dispatch
```

把终端放在 MuJoCo 窗口旁边，便于看到工位变化。下表为本机一次固定场景的仿真时间，现场以实际进度为准。

| 观察时刻 | 画面和日志 | 建议讲解 |
|---|---|---|
| 13.03 s | 双臂持箱离架，目标为 ST-01 | 调度层比较两处工位的运输、退台和返程条件，选出当前目标。 |
| 21.77 s | 运输进度 50.06%，ST-01 报告占用，目标变为 ST-02 | 工单只规定何时发出占用消息。调度器从机器人当前位置重新选站、规划路径，双臂保持持箱。 |
| 42.31 s | 到达 ST-02 并对正 | 新工位的站位、放置区域和撤离目标一并更新。 |
| 68.70 s | 完成放置核验并返回起点 | 接到变化后，机器人完成了新目标下的搬运闭环。 |

**复现带行人和三处静态障碍的版本**　用下面的命令查看实时仿真及决策看板。录像有加速和定格，下面的时间以仿真时钟为准。

```powershell
python -m experiments.run_single_demo --start-id S-01 --rack-id R-01 --shelf-level mid --box-color blue --dx 0 --seed 210 --obstacles 3 --pedestrian-speed 0.35 --mission configs/brain_dispatch.yaml --viewer --dashboard --output-dir experiments/results/dispatch_traffic
```

这次运行在 22.57 s 收到 ST-01 占用通知，持箱进度 50.04%。重新规划时到 ST-02 的路径长 5.96 m，随后机器人根据障碍位置调整路线，49.36 s 在传送带右端对正，107.69 s 完成返程。放置入框，记录到 0 次碰撞。

**老师问“大脑体现在哪里”时可以这样回答。**

> 上层根据工单决定找哪个箱、送到哪里。它会排除已占用或不可达的工位，再根据路长、转向和近障风险选择路线。运输途中收到新消息时，它能修改正在执行的目标。底层继续负责走稳、抓牢和避障。

### 备选 · 老师现场发通知

```powershell
python -m experiments.run_single_demo --fixed-baseline --viewer --brain --dashboard --output-dir experiments/results/live
```

等终端显示“开始持箱运输”，在网页当前工位旁点一次**通知占用**。观察工位评分、剩余路径及机器人的转向。进入“到站对正”后工位锁定。若两站都被占用，系统将安全停止。手动演示时不要同时加载半程自动通知。

### 追问 · 三色选箱与抓取确认

```powershell
python -m experiments.run_single_demo --fixed-baseline --viewer --inventory configs/inspection_bins.yaml --task "把红箱送到最优工位" --force-check --dashboard --output-dir experiments/results/red
```

将“红箱”换成“蓝箱”或“绿箱”即可改变任务。观察选中的架位、实测尺寸和双腕预抱间距。回放时点**定位夹持**，查看起箱瞬间的左右指垫力。若要继续展示改派，可在持箱途中手动发通知。

**回到原版演示**　关闭窗口，运行 `python -m experiments.run_single_demo --viewer`。全部新增功能默认关闭。若只想隐藏网页，去掉 `--dashboard` 并保留 `--brain` 或 `--mission`。

## 3. 组员如何决定保留哪些功能

| 功能 | 入口 | 依赖与限制 |
|---|---|---|
| 工单调度 | `--brain`、`--task` 或 `--mission` | 支持约定句式的中文单箱工单。显式指定工位后，不能自动改送其他工位 |
| 决策可视化 | `--dashboard` | 独立浏览器页面。仅用 `--brain` 即可在后台调度 |
| 未知尺寸抓取 | `--adaptive-grasp` | 头部 RGB-D 测箱沿，按实测尺寸调整双臂。依赖已知层板高度和可见箱沿，无需二维码 |
| 变尺寸或多箱 | `--box-size 0.36 0.25 0.195` 或 `--inventory` | 二选一，自动启用自适应。尺寸按夹持跨度、深度、高度填写，单位米，供物理建模使用 |
| 双侧指垫力确认 | `--force-check` | 可单独启用。每侧有效指垫法向力之和至少 1 N，连续保持 0.30 s 后才允许起箱 |

上述扩展会启用调度，只有 `--dashboard` 打开网页。抓取增强使用默认 `freebase` 模式。演示不启用仿真真值输入或焊接辅助。

**答辩边界**　工位占用来自模拟车间消息或现场按钮，触发进度按基座在持箱路径上的实际位置计算。调度采用规则和路径评分。指垫力来自 MuJoCo 接触求解，不能据此宣称实机测力或每根手指都已贴合。三色变尺寸抓取已验证中层，未覆盖任意层高、尺寸与遮挡组合。

## 4. 验收、回放与现场排查

**通过条件**　正常任务应显示 `state=DONE`，识别、抓取、运输、放置、返程五阶段全部为 `SUCCESS`。自动改派还应在 `decision.json` 中依次看到 `UPDATE → SWITCH → REPLAN`，并在 `events.json` 确认终点为 ST-02、`place_gt_inside` 为真、`collision_events` 为 0。安全停止也可能返回退出码 0，请以任务记录为准。

| 原布局验证项目 | 工位移动前的本机记录 |
|---|---|
| 原流程兼容 | 固定基准 47.52 s 完成，轨迹文件与三层基线逐字节一致。半程工单开关看板时轨迹也一致 |
| 三色选箱 | 蓝、红、绿分别作为目标均完成搬运，其他两箱位移记录为 0.000 mm |
| 红箱抓取 | 建模 360 × 250 × 195 mm，测得 359.9 × 250.0 × 195.0 mm。左右指垫力 16.75 / 13.59 N，离架 98.3 mm，超过原 80 mm 下限 |
| 保护行为 | 445 mm 宽箱触发拒抓。两站先后占用时进入 `FAIL_SAFE`，未执行放箱 |
| 自动测试 | 共 211 项分批通过，含原有 138 项和新增 73 项。固定案例与测试数不代表随机场景成功率 |

```powershell
# 两项端到端验收，覆盖半程改派和三箱选红
python -m pytest -q tests/test_decision_e2e.py

# 全量回归，包含耗时较长的物理仿真
python -m pytest -q tests
```

- **提前备份回放。** 给首选命令追加 `--dashboard` 并完整跑一轮，将 `experiments/results/dispatch/decision.html` 单独复制到答辩电脑，双击即可离线回放。结果目录未提交到 Git，同一路径重跑会覆盖同名文件。
- **网页未自动打开。** 复制终端中以 `http://127.0.0.1` 开头的完整地址。只有实时页面接受工位通知。
- **窗口在结尾定格。** 这是默认行为。按 `R` 重开，按空格暂停或继续，关窗查看终端汇总。也可在命令末尾加 `--hold-end 0` 自动退出。
