#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PiPER Sim-to-Real 同构设备抽象层（Python 3.10+ 兼容，支持 sim / real 无缝切换）。

安全铁律（严格遵循 physical_robot_safety 规范与真机实测教训）：
1. 限速保护：真机默认单关节峰值速度 <= 25°/s (0.44 rad/s <= 0.50 rad/s)，
   硬上限 55°/s (0.96 rad/s <= 1.00 rad/s)，全程平滑插值、禁止单步大跳变；
2. 固件限位同步：sim 与 real 共用真机更严的固件合法区间，特别是 j5 规划上限 67°；
3. 指尖碰桌预检：按真实指尖（法兰 +Z 130mm）逐点预检整条轨迹，防止撞桌；
4. 防摔落退出：通过 try/finally + SIGINT/SIGTERM 捕获，任意异常或 Ctrl+C 时
   先读取当前真实关节角 -> 安全撤离到 PICK_HOME -> 平滑回直立零位 ZERO_Q ->
   独立确认编码器到位 (< 1.5°) 后才允许失能电机。
"""

from __future__ import annotations

import abc
import math
import os
import signal
import sys
import time
from typing import Optional

import numpy as np

DEFAULT_REAL_CALIB_PATH = os.path.expanduser('~/piper_rl/duck_visual_calibration.npz')

# 真机固件合法区间（度）—— 仿真与真机强制统一采用真机更严约束
JOINT_LIMITS_DEG = (
    (-150.0, 150.0),
    (0.0, 180.0),
    (-170.0, 0.0),
    (-100.0, 100.0),
    (-70.0, 70.0),
    (-120.0, 120.0),
)
JOINT_LIMITS_RAD = tuple(
    (math.radians(lo), math.radians(hi)) for lo, hi in JOINT_LIMITS_DEG
)

# j5 规划软上限（离 70° 固件硬顶留 3° 安全余量，防静默钳位）
J5_PLAN_CAP_DEG = 67.0
J5_PLAN_CAP_RAD = math.radians(J5_PLAN_CAP_DEG)

# 速度安全参数（度/秒）
DEFAULT_REAL_PEAK_DPS = 25.0   # ~0.436 rad/s（满足初次真机 <= 0.50 rad/s）
MAX_REAL_PEAK_DPS = 55.0       # ~0.960 rad/s（满足硬天花板 <= 1.00 rad/s）

# 关键安全姿态（度）
ZERO_Q_DEG = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
PICK_HOME_Q_DEG = np.array([-2.0, 20.0, -20.0, 0.0, 20.0, -2.0], dtype=np.float64)
# 真机腕部安全扫描姿态（与最新 duck_visual_calibration.npz 一致，j5=45° 远离 67° 软上限）
REAL_SCAN_Q_DEG = np.array([0.0, 25.0, -35.0, 0.0, 45.0, 0.0], dtype=np.float64)
# 真机已验证的竖直向下抓取法兰姿态（RzRyRx，避开 ±180° 奇异）
REAL_VERT_RPY_DEG = (179.9, 0.0, 179.9)

# 真机法兰到夹持中心 / 指尖偏移（米，沿法兰 +Z）
REAL_TOOL_GRIP_M = 0.084
REAL_TOOL_TIP_M = 0.130
TIP_TABLE_MARGIN_M = 0.005


def check_joint_limits_deg(q_deg: np.ndarray, check_j5_cap: bool = True) -> tuple[bool, str]:
  """校验 6 轴关节角（度）是否在真机固件安全范围内。"""
  q = np.asarray(q_deg, dtype=np.float64)
  if q.shape != (6,):
    return False, f'关节维度错误: {q.shape}'
  for i, (lo, hi) in enumerate(JOINT_LIMITS_DEG):
    if q[i] < lo - 1e-4 or q[i] > hi + 1e-4:
      return False, f'j{i+1}={q[i]:.2f}° 超出固件区间 [{lo}, {hi}]'
  if check_j5_cap and abs(q[4]) > J5_PLAN_CAP_DEG + 1e-4:
    return False, f'j5={q[4]:.2f}° 超过规划软上限 ±{J5_PLAN_CAP_DEG}°'
  return True, 'OK'


class PiperDevice(abc.ABC):
  """仿真与真机共用的最小机械臂 + 相机接口。"""

  mode: str = 'sim'
  table_z_m: float = 0.0

  @abc.abstractmethod
  def connect(self, enable_motors: bool = True) -> None:
    """连接设备（stage 0 只读体检时 enable_motors=False）。"""

  @abc.abstractmethod
  def get_joints_deg(self) -> np.ndarray:
    """读取当前 6 轴实际关节角（度）。"""

  @abc.abstractmethod
  def get_gripper_mm(self) -> float:
    """读取当前夹爪实际总开口宽度（毫米，0~70 mm）。"""

  @abc.abstractmethod
  def solve_top_down_ik_deg(
      self,
      target_xy: tuple[float, float],
      grasp_center_z_m: float,
      q_seed_deg: Optional[np.ndarray] = None,
      wrist_yaw_deg: float = 0.0,
  ) -> tuple[Optional[np.ndarray], str]:
    """求解垂直向下（0° 俯仰）抓取对应的 6 轴关节角（度），并做限位/可达性预检。"""

  @abc.abstractmethod
  def move_joints_deg(
      self,
      q_target_deg: np.ndarray,
      duration_s: float = 2.0,
      peak_dps: float = DEFAULT_REAL_PEAK_DPS,
  ) -> None:
    """以平滑轨迹、受限峰值速度移动到目标关节角（度）。"""

  @abc.abstractmethod
  def set_gripper_mm(
      self, width_mm: float, effort: int = 1200, wait_s: float = 0.65
  ) -> float:
    """控制夹爪开合（width_mm=70 全开，0 闭合夹紧），返回动作后的实际开口（mm）。"""

  @abc.abstractmethod
  def capture_bgr(self, camera_name: str = 'scan') -> tuple[np.ndarray, dict]:
    """拍摄一帧 BGR 图像并返回用于反投影的相机上下文 dict。"""

  @abc.abstractmethod
  def safe_park_and_close(self, disable_after_park: bool = True) -> None:
    """防摔落收尾：先从当前位置安全折回 -> 归直立零位并核验 -> 再失能关闭。"""

  def step_settle(self, seconds: float = 0.5) -> None:
    """等待桌面物体物理静止。"""
    time.sleep(seconds)


class SimPiperDevice(PiperDevice):
  """基于 MuJoCo 4.0.1 的仿真设备实现（用于真机部署前全流程干跑验证）。"""

  mode = 'sim'

  def __init__(
      self,
      randomize: bool = False,
      seed: int = 0,
      cam_width: int = 640,
      cam_height: int = 480,
  ):
    demo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if demo_root not in sys.path:
      sys.path.insert(0, demo_root)
    import ik_pick_place
    import mujoco
    import scene_builder

    self._mujoco = mujoco
    self._scene_builder = scene_builder
    self._ik_mod = ik_pick_place
    self.randomize = randomize
    self.seed = seed
    self.cam_width = cam_width
    self.cam_height = cam_height
    self.table_z_m = 0.0

    self.model = None
    self.data = None
    self.ik = None
    self.renderer = None
    self._jnt_qpos_adrs: list[int] = []
    self._act_ids: list[int] = []
    self._j7_adr: int = 0

  def connect(self, enable_motors: bool = True) -> None:
    del enable_motors
    rng = np.random.default_rng(self.seed)
    obj_pos, obj_yaw = (
        self._scene_builder.sample_random_object_poses(rng)
        if self.randomize
        else (None, None)
    )
    spec = self._scene_builder.build_piper_pick_place_spec(
        show_props=True, object_positions=obj_pos, object_yaws=obj_yaw
    )
    self.model = spec.compile()
    self.data = self._mujoco.MjData(self.model)
    self.ik = self._ik_mod.PiperIKSolver(self.model, site_name='grasp_pad')
    self._jnt_qpos_adrs = list(self.ik.qpos_adrs)
    self._j7_adr = int(
        self.model.jnt_qposadr[
            self._mujoco.mj_name2id(
                self.model, self._mujoco.mjtObj.mjOBJ_JOINT, 'joint7'
            )
        ]
    )
    self._act_ids = [
        self._mujoco.mj_name2id(
            self.model, self._mujoco.mjtObj.mjOBJ_ACTUATOR, n
        )
        for n in self._ik_mod.ACTUATOR_NAMES
    ]

    # 初始化到安全直立零位附近（与真机开机一致）
    q0_rad = np.radians(PICK_HOME_Q_DEG)
    for adr, v in zip(self._jnt_qpos_adrs, q0_rad):
      self.data.qpos[adr] = float(v)
    j8_adr = int(
        self.model.jnt_qposadr[
            self._mujoco.mj_name2id(
                self.model, self._mujoco.mjtObj.mjOBJ_JOINT, 'joint8'
            )
        ]
    )
    self.data.qpos[self._j7_adr] = 0.035
    self.data.qpos[j8_adr] = -0.035
    for aid, v in zip(self._act_ids, (*q0_rad, 0.035)):
      self.data.ctrl[aid] = float(v)
    self._mujoco.mj_forward(self.model, self.data)
    self.step_settle(0.3)
    self.renderer = self._mujoco.Renderer(
        self.model, height=self.cam_height, width=self.cam_width
    )

  def get_joints_deg(self) -> np.ndarray:
    q_rad = np.array(
        [float(self.data.qpos[a]) for a in self._jnt_qpos_adrs],
        dtype=np.float64,
    )
    return np.degrees(q_rad)

  def get_gripper_mm(self) -> float:
    return float(self.data.qpos[self._j7_adr]) * 2000.0

  def solve_top_down_ik_deg(
      self,
      target_xy: tuple[float, float],
      grasp_center_z_m: float,
      q_seed_deg: Optional[np.ndarray] = None,
      wrist_yaw_deg: float = 0.0,
  ) -> tuple[Optional[np.ndarray], str]:
    target = np.array(
        [float(target_xy[0]), float(target_xy[1]), float(grasp_center_z_m)],
        dtype=np.float64,
    )
    base_yaw = math.atan2(target[1], target[0])
    rot = self._ik_mod.top_down_rotation(
        base_yaw=base_yaw, wrist_yaw=math.radians(wrist_yaw_deg)
    )
    q_seed_rad = (
        np.radians(q_seed_deg) if q_seed_deg is not None else None
    )
    q_sol_rad, pe, re = self.ik.solve(
        target, target_rot=rot, q_init=q_seed_rad
    )
    q_sol_deg = np.degrees(q_sol_rad)
    if pe > 0.004 or re > 0.06:
      return None, f'IK 未收敛 (pos_err={pe*1000:.1f}mm, rot_err={math.degrees(re):.1f}°)'
    ok, msg = check_joint_limits_deg(q_sol_deg, check_j5_cap=True)
    if not ok:
      return None, msg
    return q_sol_deg, 'OK'

  def move_joints_deg(
      self,
      q_target_deg: np.ndarray,
      duration_s: float = 2.0,
      peak_dps: float = DEFAULT_REAL_PEAK_DPS,
  ) -> None:
    q1 = np.asarray(q_target_deg, dtype=np.float64)
    ok, msg = check_joint_limits_deg(q1, check_j5_cap=False)
    if not ok:
      raise ValueError(f'[SimPiperDevice] 拒绝越界指令: {msg}')
    q0 = self.get_joints_deg()
    dq_max = float(np.max(np.abs(q1 - q0)))
    # 按五次多项式峰值速度系数 1.875 自动拉长时长，保持与真机一致的限速语义
    peak_dps = min(float(peak_dps), MAX_REAL_PEAK_DPS)
    t_eff = max(float(duration_s), 1.875 * dq_max / max(peak_dps, 1.0))
    n_steps = max(1, int(t_eff / self.model.opt.timestep))
    g_hold = float(self.data.ctrl[self._act_ids[6]])
    for i in range(1, n_steps + 1):
      tau = i / n_steps
      s = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
      q_cmd_rad = np.radians(q0 + (q1 - q0) * s)
      for j in range(6):
        self.data.ctrl[self._act_ids[j]] = float(q_cmd_rad[j])
      self.data.ctrl[self._act_ids[6]] = g_hold
      self._mujoco.mj_step(self.model, self.data)

  def set_gripper_mm(
      self, width_mm: float, effort: int = 1200, wait_s: float = 0.65
  ) -> float:
    del effort
    g_start = float(self.data.qpos[self._j7_adr])
    g_goal = float(np.clip(width_mm / 2000.0, 0.002, 0.035))
    n_steps = max(1, int(wait_s / self.model.opt.timestep))
    for i in range(1, n_steps + 1):
      alpha = i / n_steps
      s = 0.5 - 0.5 * math.cos(math.pi * alpha)
      self.data.ctrl[self._act_ids[6]] = (1.0 - s) * g_start + s * g_goal
      self._mujoco.mj_step(self.model, self.data)
    return self.get_gripper_mm()

  def capture_bgr(self, camera_name: str = 'scan') -> tuple[np.ndarray, dict]:
    import cv2

    cam = 'overhead' if camera_name == 'scan' else camera_name
    opt = self._mujoco.MjvOption()
    opt.sitegroup[:] = 0
    self.renderer.update_scene(self.data, camera=cam, scene_option=opt)
    rgb = self.renderer.render()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cam_id = self._mujoco.mj_name2id(
        self.model, self._mujoco.mjtObj.mjOBJ_CAMERA, cam
    )
    ctx = {
        'kind': 'mujoco',
        'model': self.model,
        'data': self.data,
        'cam_id': cam_id,
        'width': self.cam_width,
        'height': self.cam_height,
    }
    return bgr, ctx

  def step_settle(self, seconds: float = 0.5) -> None:
    n_steps = max(1, int(seconds / self.model.opt.timestep))
    for _ in range(n_steps):
      self._mujoco.mj_step(self.model, self.data)

  def get_gt_object_pos(self, obj_name: str) -> Optional[np.ndarray]:
    """仅用于仿真模式最终物理验收统计，绝不参与控制。"""
    bid = self._mujoco.mj_name2id(
        self.model, self._mujoco.mjtObj.mjOBJ_BODY, obj_name
    )
    if bid < 0:
      return None
    return self.data.xpos[bid].copy()

  def safe_park_and_close(self, disable_after_park: bool = True) -> None:
    del disable_after_park
    try:
      if self.model is not None and self.data is not None:
        self.move_joints_deg(PICK_HOME_Q_DEG, duration_s=1.2, peak_dps=35.0)
        self.move_joints_deg(ZERO_Q_DEG, duration_s=1.2, peak_dps=35.0)
    finally:
      if self.renderer is not None:
        try:
          self.renderer.close()
        except Exception:
          pass
        self.renderer = None


class RealPiperDevice(PiperDevice):
  """真实 PiPER 机械臂 + Orbbec Gemini 2（UVC）设备实现。

  运行环境：Ubuntu 22.04（piper_env）+ can0 @ 1 Mbps + 已有 piper_arm.py / real_vision.py。
  """

  mode = 'real'

  def __init__(
      self,
      can_port: str = 'can0',
      calib_path: str = DEFAULT_REAL_CALIB_PATH,
      piper_rl_dir: Optional[str] = None,
      peak_dps: float = DEFAULT_REAL_PEAK_DPS,
  ):
    self.can_port = can_port
    self.calib_path = calib_path
    self.piper_rl_dir = piper_rl_dir
    self.default_peak_dps = min(float(peak_dps), MAX_REAL_PEAK_DPS)

    self.arm = None
    self.cam = None
    self.calib: dict = {}
    self._motors_enabled = False
    self._closing = False
    self._prev_sigint = None
    self._prev_sigterm = None

  def _install_signal_handlers(self) -> None:
    def _handle_stop(signum, frame):
      del frame
      print(f'\n[安全中断] 收到信号 {signum}，正在执行防摔落安全停机...')
      raise KeyboardInterrupt('Received termination signal')

    self._prev_sigint = signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, 'SIGTERM'):
      self._prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)

  def _restore_signal_handlers(self) -> None:
    if self._prev_sigint is not None:
      signal.signal(signal.SIGINT, self._prev_sigint)
    if self._prev_sigterm is not None and hasattr(signal, 'SIGTERM'):
      signal.signal(signal.SIGTERM, self._prev_sigterm)

  def connect(self, enable_motors: bool = True) -> None:
    if self.piper_rl_dir and self.piper_rl_dir not in sys.path:
      sys.path.insert(0, self.piper_rl_dir)

    from piper_arm import PiperArm
    from real_vision import make_camera

    if os.path.exists(self.calib_path):
      z = np.load(self.calib_path, allow_pickle=False)
      self.calib = {k: z[k] for k in z.files}
      self.table_z_m = float(self.calib.get('table_z_m', 0.004))
      print(
          f'[RealPiper] 已载入标定文件 {self.calib_path}，'
          f'table_z_m={self.table_z_m*1000:.2f} mm'
      )
    else:
      print(f'[RealPiper] 警告：未找到标定文件 {self.calib_path}，仅支持体检/手动标定')

    self._install_signal_handlers()
    self.arm = PiperArm(can=self.can_port)
    self.arm.table_z_m = self.table_z_m
    self.cam = make_camera()

    if enable_motors:
      self.arm.enable()
      self._motors_enabled = True
      print('[RealPiper] 6 轴驱动器已使能并建立位置保持')
    else:
      ok, en = self.arm.is_enabled(settle_s=0.3)
      print(f'[RealPiper] 只读体检模式（未主动使能），当前使能状态={ok} {en}')

  def get_joints_deg(self) -> np.ndarray:
    assert self.arm is not None
    return np.asarray(self.arm.joints_deg(), dtype=np.float64)

  def get_gripper_mm(self) -> float:
    assert self.arm is not None
    return float(self.arm.grip_status_mm())

  def solve_top_down_ik_deg(
      self,
      target_xy: tuple[float, float],
      grasp_center_z_m: float,
      q_seed_deg: Optional[np.ndarray] = None,
      wrist_yaw_deg: float = 0.0,
  ) -> tuple[Optional[np.ndarray], str]:
    """用官方同源解析逆解计算垂直向下抓放位姿（将夹持中心换算到法兰面）。"""
    assert self.arm is not None
    # 关键几何换算：垂直向下时 法兰 Z = 夹持中心 Z + REAL_TOOL_GRIP_M (0.084m)
    flange_z = float(grasp_center_z_m) + REAL_TOOL_GRIP_M
    tip_z = flange_z - REAL_TOOL_TIP_M
    if tip_z < self.table_z_m + TIP_TABLE_MARGIN_M:
      return (
          None,
          f'指尖预检拦截：tip_z={tip_z*1000:.1f}mm < 桌面安全线'
          f' {(self.table_z_m + TIP_TABLE_MARGIN_M)*1000:.1f}mm',
      )

    # 采用真机已验证的竖直向下抓取姿态 REAL_VERT_RPY_DEG=(179.9, 0.0, 179.9)
    rpy_deg = [
        REAL_VERT_RPY_DEG[0],
        REAL_VERT_RPY_DEG[1],
        REAL_VERT_RPY_DEG[2] + float(wrist_yaw_deg),
    ]
    xyz_m = [float(target_xy[0]), float(target_xy[1]), flange_z]
    seed = (
        np.asarray(q_seed_deg, dtype=np.float64)
        if q_seed_deg is not None
        else REAL_SCAN_Q_DEG.copy()
    )
    q = self.arm.reachable_q(
        xyz_m, rpy_deg, q_seed=seed, j5_cap=J5_PLAN_CAP_DEG
    )
    if q is None:
      return (
          None,
          f'真机不可达或 j5 超 {J5_PLAN_CAP_DEG}° 软上限：'
          f'xyz=({xyz_m[0]*1000:.0f},{xyz_m[1]*1000:.0f},{xyz_m[2]*1000:.0f})mm',
      )
    ok, msg = check_joint_limits_deg(q, check_j5_cap=True)
    if not ok:
      return None, msg
    return np.asarray(q, dtype=np.float64), 'OK'

  def move_joints_deg(
      self,
      q_target_deg: np.ndarray,
      duration_s: float = 2.5,
      peak_dps: float = DEFAULT_REAL_PEAK_DPS,
  ) -> None:
    assert self.arm is not None
    capped_dps = min(float(peak_dps), MAX_REAL_PEAK_DPS)
    # 复用 PiperArm.movej 内置的指尖轨迹预检 + 4 层跟踪/卡阻/故障看门狗
    self.arm.movej(
        np.asarray(q_target_deg, dtype=np.float64),
        T=max(float(duration_s), 1.0),
        speed=35,
        check=True,
        peak_dps=capped_dps,
    )

  def set_gripper_mm(
      self, width_mm: float, effort: int = 1200, wait_s: float = 0.65
  ) -> float:
    assert self.arm is not None
    if width_mm >= 15.0:
      self.arm.grip_open(mm=float(np.clip(width_mm, 0.0, 70.0)))
    else:
      self.arm.grip_close_force(effort=int(np.clip(effort, 300, 2000)))
    time.sleep(wait_s)
    return self.get_gripper_mm()

  def capture_bgr(self, camera_name: str = 'scan') -> tuple[np.ndarray, dict]:
    del camera_name
    assert self.cam is not None and self.arm is not None
    # 刷新缓冲取最新帧（避免读取旧缓存帧）
    bgr = self.cam.read_bgr()
    for _ in range(3):
      bgr = self.cam.read_bgr()
    t_f, R_f, _, q_fb = self.arm.fk_flange_live()
    ctx = {
        'kind': 'real_handeye',
        'K': self.calib.get('K', getattr(self.cam, 'K', None)),
        'R_cam2gripper': self.calib.get('R_cam2gripper'),
        't_cam2gripper': self.calib.get('t_cam2gripper'),
        'H_px2world': self.calib.get('H_px2world'),
        'scan_joints_deg': self.calib.get('scan_joints_deg'),
        'R_flange2base': R_f,
        't_flange2base': t_f,
        'q_fb_deg': q_fb,
        'table_z_m': self.table_z_m,
    }
    return bgr, ctx

  def safe_park_and_close(self, disable_after_park: bool = True) -> None:
    """防摔落收尾：永远不在悬空或弯折姿态失能，必须回直立零位核验反馈后才失能。"""
    if self._closing:
      return
    self._closing = True
    try:
      if self.arm is not None and self._motors_enabled:
        ok, _ = self.arm.is_enabled()
        if ok:
          print('[安全停机] 1/3 平滑收回到安全折叠姿态 PICK_HOME...')
          try:
            self.arm.movej(
                PICK_HOME_Q_DEG, T=2.5, speed=30, check=True, peak_dps=25.0
            )
          except Exception as exc:
            print(f'[安全停机] 收回 PICK_HOME 异常（尝试跳过直奔零位）: {exc}')

          print('[安全停机] 2/3 平滑回到直立零位 ZERO_Q 并核验编码器反馈...')
          self.arm.go_zero(T=2.8, speed=25, tol_deg=1.5)

          if disable_after_park:
            print('[安全停机] 3/3 零位已确认，安全失能臂电机（夹爪保持）')
            self.arm.disable()
            self._motors_enabled = False
    except Exception as exc:
      print(
          f'[安全停机警告] 未能确认回到直立零位：{exc}\n'
          '  >>> 为防止机械臂重力下坠，脚本已拒绝自动失能！请扶稳机械臂后再手动处理。'
      )
    finally:
      if self.cam is not None:
        try:
          self.cam.close()
        except Exception:
          pass
      self._restore_signal_handlers()
