"""测试专用自包含 MuJoCo 双臂 7-DOF×2 + 3-DOF 底座 + 料架 + 蓝箱 + 工作台模型。"""

from __future__ import annotations

from typing import Tuple

import mujoco

LEFT_ARM_JOINTS = (
    "l_shoulder_pitch",
    "l_shoulder_roll",
    "l_shoulder_yaw",
    "l_elbow_pitch",
    "l_wrist_roll",
    "l_wrist_pitch",
    "l_wrist_yaw",
)

RIGHT_ARM_JOINTS = (
    "r_shoulder_pitch",
    "r_shoulder_roll",
    "r_shoulder_yaw",
    "r_elbow_pitch",
    "r_wrist_roll",
    "r_wrist_pitch",
    "r_wrist_yaw",
)

BASE_JOINTS = ("base_x", "base_y", "base_yaw")

TEST_DUAL_ARM_XML = """
<mujoco model="kuavo_a1_test_bench">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" solver="Newton" iterations="60"/>

  <default>
    <joint damping="2.5" armature="0.05"/>
    <geom friction="1.3 0.02 0.01" solref="0.01 1.0" solimp="0.95 0.99 0.001"/>
  </default>

  <worldbody>
    <light pos="0.5 -0.5 3.0" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.85 0.85 0.85 1"/>

    <!-- 原料架：前缘在 x=0.95, 台面顶面 z=0.80 -->
    <body name="rack" pos="1.20 0.0 0.40">
      <geom name="rack_shelf" type="box" size="0.25 0.50 0.40" rgba="0.45 0.45 0.48 1"/>
    </body>

    <!-- 蓝色周转箱：0.34(Y) x 0.24(X) x 0.18(Z), mass=1.0 kg -->
    <body name="blue_box" pos="1.20 0.0 0.89">
      <freejoint name="blue_box_free"/>
      <geom name="blue_box_geom"
            type="box"
            size="0.12 0.17 0.09"
            mass="1.0"
            friction="1.5 0.03 0.01"
            rgba="0.10 0.35 0.85 1"/>
    </body>

    <!-- 工作台：顶面 z=0.78 -->
    <body name="workbench" pos="0.0 -1.50 0.39">
      <geom name="workbench_geom" type="box" size="0.40 0.40 0.39" rgba="0.55 0.50 0.45 1"/>
    </body>

    <!-- 3-DOF 平面整体移动底座 + 躯干 + 7-DOF 双臂 -->
    <body name="base_link" pos="0.0 0.0 0.0">
      <joint name="base_x" type="slide" axis="1 0 0" range="-3.0 3.0" damping="12.0"/>
      <joint name="base_y" type="slide" axis="0 1 0" range="-3.0 3.0" damping="12.0"/>
      <joint name="base_yaw" type="hinge" axis="0 0 1" range="-6.2832 6.2832" damping="8.0"/>

      <body name="torso" pos="0.0 0.0 0.95">
        <geom name="torso_geom" type="box" size="0.10 0.16 0.25" mass="15.0" contype="0" conaffinity="0" rgba="0.25 0.28 0.32 1"/>

        <!-- 左臂 7-DOF -->
        <body name="l_shoulder" pos="0.0 0.22 0.08">
          <joint name="l_shoulder_pitch" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
          <joint name="l_shoulder_roll" type="hinge" axis="1 0 0" range="-1.8 1.8"/>
          <joint name="l_shoulder_yaw" type="hinge" axis="0 0 1" range="-2.0 2.0"/>
          <geom name="l_upper" type="capsule" fromto="0 0 0 0 0 -0.28" size="0.03" mass="1.2" contype="0" conaffinity="0" rgba="0.7 0.7 0.7 1"/>

          <body name="l_elbow" pos="0.0 0.0 -0.28">
            <joint name="l_elbow_pitch" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
            <geom name="l_forearm" type="capsule" fromto="0 0 0 0.32 0 0" size="0.028" mass="1.0" contype="0" conaffinity="0" rgba="0.7 0.7 0.7 1"/>

            <body name="l_wrist" pos="0.32 0.0 0.0">
              <joint name="l_wrist_roll" type="hinge" axis="1 0 0" range="-2.5 2.5"/>
              <joint name="l_wrist_pitch" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
              <joint name="l_wrist_yaw" type="hinge" axis="0 0 1" range="-2.5 2.5"/>
              <!-- 左手掌：中心相对 ee_left 向 +Y 偏 0.015 m，故 ee_left 正好位于内侧掌面 -->
              <geom name="left_palm_geom" type="box" pos="0.0 0.015 0.0" size="0.06 0.015 0.05" mass="0.4" friction="1.5 0.03 0.01" rgba="0.9 0.4 0.2 1"/>
              <site name="ee_left" pos="0.0 0.0 0.0" size="0.012" rgba="0 1 0 1"/>
            </body>
          </body>
        </body>

        <!-- 右臂 7-DOF -->
        <body name="r_shoulder" pos="0.0 -0.22 0.08">
          <joint name="r_shoulder_pitch" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
          <joint name="r_shoulder_roll" type="hinge" axis="1 0 0" range="-1.8 1.8"/>
          <joint name="r_shoulder_yaw" type="hinge" axis="0 0 1" range="-2.0 2.0"/>
          <geom name="r_upper" type="capsule" fromto="0 0 0 0 0 -0.28" size="0.03" mass="1.2" contype="0" conaffinity="0" rgba="0.7 0.7 0.7 1"/>

          <body name="r_elbow" pos="0.0 0.0 -0.28">
            <joint name="r_elbow_pitch" type="hinge" axis="0 1 0" range="-2.6 2.6"/>
            <geom name="r_forearm" type="capsule" fromto="0 0 0 0.32 0 0" size="0.028" mass="1.0" contype="0" conaffinity="0" rgba="0.7 0.7 0.7 1"/>

            <body name="r_wrist" pos="0.32 0.0 0.0">
              <joint name="r_wrist_roll" type="hinge" axis="1 0 0" range="-2.5 2.5"/>
              <joint name="r_wrist_pitch" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
              <joint name="r_wrist_yaw" type="hinge" axis="0 0 1" range="-2.5 2.5"/>
              <!-- 右手掌：中心相对 ee_right 向 -Y 偏 0.015 m，故 ee_right 正好位于内侧掌面 -->
              <geom name="right_palm_geom" type="box" pos="0.0 -0.015 0.0" size="0.06 0.015 0.05" mass="0.4" friction="1.5 0.03 0.01" rgba="0.9 0.4 0.2 1"/>
              <site name="ee_right" pos="0.0 0.0 0.0" size="0.012" rgba="0 1 0 1"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <equality>
    <!-- 默认关闭，仅在启用 gated_weld 且满足双侧接触稳定条件时动态写入相对位姿后开启 -->
    <weld name="box_grasp_weld" body1="torso" body2="blue_box" active="false" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </equality>

  <actuator>
    <position name="act_base_x" joint="base_x" kp="600" kv="80"/>
    <position name="act_base_y" joint="base_y" kp="600" kv="80"/>
    <position name="act_base_yaw" joint="base_yaw" kp="400" kv="50"/>

    <position name="act_l_shoulder_pitch" joint="l_shoulder_pitch" kp="300" kv="30"/>
    <position name="act_l_shoulder_roll" joint="l_shoulder_roll" kp="300" kv="30"/>
    <position name="act_l_shoulder_yaw" joint="l_shoulder_yaw" kp="200" kv="20"/>
    <position name="act_l_elbow_pitch" joint="l_elbow_pitch" kp="250" kv="25"/>
    <position name="act_l_wrist_roll" joint="l_wrist_roll" kp="150" kv="15"/>
    <position name="act_l_wrist_pitch" joint="l_wrist_pitch" kp="150" kv="15"/>
    <position name="act_l_wrist_yaw" joint="l_wrist_yaw" kp="150" kv="15"/>

    <position name="act_r_shoulder_pitch" joint="r_shoulder_pitch" kp="300" kv="30"/>
    <position name="act_r_shoulder_roll" joint="r_shoulder_roll" kp="300" kv="30"/>
    <position name="act_r_shoulder_yaw" joint="r_shoulder_yaw" kp="200" kv="20"/>
    <position name="act_r_elbow_pitch" joint="r_elbow_pitch" kp="250" kv="25"/>
    <position name="act_r_wrist_roll" joint="r_wrist_roll" kp="150" kv="15"/>
    <position name="act_r_wrist_pitch" joint="r_wrist_pitch" kp="150" kv="15"/>
    <position name="act_r_wrist_yaw" joint="r_wrist_yaw" kp="150" kv="15"/>
  </actuator>
</mujoco>
"""


def build_test_model() -> Tuple[mujoco.MjModel, mujoco.MjData]:
    """加载测试专用 MuJoCo 双臂仿真模型并返回 (model, data)。"""
    model = mujoco.MjModel.from_xml_string(TEST_DUAL_ARM_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def set_base_pose(model: mujoco.MjModel, data: mujoco.MjData, x: float, y: float, yaw: float) -> None:
    """按关节名与执行器名设置 3-DOF 底座初始位置与控制目标（不硬编码索引）。"""
    for jname, aname, val in (
        ("base_x", "act_base_x", x),
        ("base_y", "act_base_y", y),
        ("base_yaw", "act_base_yaw", yaw),
    ):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
        data.qpos[model.jnt_qposadr[jid]] = val
        data.ctrl[aid] = val
    mujoco.mj_forward(model, data)


def get_arm_actuator_indices(model: mujoco.MjModel) -> Tuple[list[int], list[int]]:
    """按名称查询左右臂执行器索引。"""
    left_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in LEFT_ARM_JOINTS]
    right_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in RIGHT_ARM_JOINTS]
    return left_ids, right_ids
