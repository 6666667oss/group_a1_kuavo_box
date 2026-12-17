# 模型来源、许可证与本组修改记录

> 依据任务书 §1.2、§7.2 与课程总计划书附录 D，任何第三方模型、开源代码或自建教学简化均须在此写明来源、版本、许可证、用途及本组修改与验证范围，明确区分 **直接复用** / **修改后使用** / **本组实现**。

## 1. Kuavo 机器人模型与官方参考来源（附录 D）

| 项目 | 填写内容 |
|---|---|
| 模型名称 | 乐聚 Kuavo 人形机器人官方开源模型（双臂双手结构） |
| 乐聚开源生态文档 | https://www.kdc.docs.lejurobot.com/leju_ecosystem/ |
| 官方开源仓库参考 | https://github.com/LejuRobotics/kuavo-ros-opensource 与 https://github.com/LejuRobotics/LejuLab-Deploy |
| MuJoCo 文档基线 | https://mujoco.readthedocs.io/en/3.2.0/models.html （本组锁定 `mujoco==3.2.7`） |
| 实际采用版本 / Commit | 待 M1 拉取模型放入 `robots/kuavo/` 后填写 |
| 开源许可证 | 待核对官方仓库 LICENSE 后填写 |
| 使用类别 | `修改后使用`（保留上肢/双臂/双手结构与外观，补充 3-DOF 整体移动副及末端 site/相机） |

## 2. 本组对模型文件的修改记录

| 日期 | 修改文件 | 修改内容 | 修改原因 | 修改人 | 验证结果 |
|---|---|---|---|---|---|
| 待填 | `robots/kuavo/...` | 接入 3-DOF 平面整体移动副（`base_x`, `base_y`, `base_yaw`）、挂载 `head_cam`、标定 `ee_left`/`ee_right` site，并预留 `box_grasp_weld` 门控辅助约束 | 按课程计划书 §3.3/§4.1 实现稳态移动与双臂隔离控制 | M1 / M4 | 待联调验证 |

## 3. 场景资产与算法实现来源

| 资产 / 模块 | 来源 | 使用类别 | 说明 |
|---|---|---|---|
| 两层原料架、蓝箱、工作台场景 | 本组自建（`scene/factory_scene.xml`） | `本组实现` | 参数记录于 `configs/scene_config.yaml` |
| 任务规划与 18 状态 FSM | 本组自建（`planning/`） | `本组实现` | 含站位筛查、抓点变换、超时与数据隔离 |
| 双臂 DLS-IK 与 SE(3) 插值控制 | 本组自建（`control/`） | `本组实现` | 基于 `mujoco.mj_jacSite` 原生雅可比实现 |
| 3-DOF 平面移动 / 门控 `weld` 兜底 | 依据课程计划书 §3.3、§4.1 允许的工程简化 | `本组实现` | 仅在开启对应模式时生效，报告与演示中如实披露 |
