"""PiPER 6-DOF 末端逆运动学（IK）与视觉闭环抓取放置状态机。

支持两种触发模式：
1. 相机视觉闭环模式（推荐）：VIEW_CLEAR 避让镜头 -> overhead 俯视扫描定位 ->
   PRE_GRASP 悬停 -> WRIST_SERVO 腕部眼在手上精对准 -> FINE_ALIGN 微调 ->
   DESCEND -> CLOSE -> LIFT -> TRANSIT -> DESCEND_PLACE -> RELEASE -> RETREAT -> SETTLE；
2. 直接坐标模式（兼容快速调试）。
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import mujoco
import numpy as np
import scene_builder

ARM_JOINT_NAMES = ('joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6')
ACTUATOR_NAMES = (*ARM_JOINT_NAMES, 'gripper')

# 常用姿态（弧度）
HOME_JOINTS = np.array([0.0, 1.57, -1.3485, 0.0, 0.0, 0.0], dtype=np.float64)
# 自然肘部向上、腕部朝下姿态（joint4=0, joint5>0, joint6=0）
READY_JOINTS = np.array([0.0, 1.65, -1.10, 0.0, 0.90, 0.0], dtype=np.float64)
# 避让俯视相机视野的停靠姿态（把臂转向左后方，保证桌面和白色区域 100% 无遮挡）
VIEW_CLEAR_JOINTS = np.array(
    [1.65, 0.85, -1.35, 0.0, 0.80, 0.0], dtype=np.float64
)

GRIPPER_OPEN = 0.035  # 单指 35 mm -> 总开口 70 mm
GRIPPER_CLOSED = 0.002  # 合拢目标（留 2 mm 避免数值穿模抖动）


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
  """将 3x3 旋转矩阵转换为轴角旋转向量（3D）。"""
  trace = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
  angle = float(np.arccos(trace))
  if angle < 1e-6:
    return np.zeros(3, dtype=np.float64)
  if abs(angle - np.pi) < 1e-4:
    axis = np.sqrt(np.maximum(0.0, (np.diag(R) + 1.0) * 0.5))
    if R[0, 1] < 0:
      axis[1] = -axis[1]
    if R[0, 2] < 0:
      axis[2] = -axis[2]
    norm = np.linalg.norm(axis)
    return (axis / max(norm, 1e-8)) * angle
  vec = np.array(
      [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
      dtype=np.float64,
  )
  return vec * (angle / (2.0 * np.sin(angle)))


def top_down_rotation(
    base_yaw: float = 0.0, wrist_yaw: float = 0.0
) -> np.ndarray:
  """构造垂直向下抓取（0° 俯仰）的末端旋转矩阵（joint4≈0, joint6≈wrist_yaw）。"""
  yaw = base_yaw + np.pi + wrist_yaw
  c, s = float(np.cos(yaw)), float(np.sin(yaw))
  return np.array(
      [
          [c, s, 0.0],
          [s, -c, 0.0],
          [0.0, 0.0, -1.0],
      ],
      dtype=np.float64,
  )


class PiperIKSolver:
  """基于 MuJoCo 雅可比阻尼最小二乘（DLS）的 PiPER 6-DOF 逆运动学求解器。"""

  def __init__(self, model: mujoco.MjModel, site_name: str = 'grasp_pad'):
    self.model = model
    self.data = mujoco.MjData(model)
    self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if self.site_id < 0:
      self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'tcp')
    self.jnt_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        for n in ARM_JOINT_NAMES
    ]
    self.qpos_adrs = [int(model.jnt_qposadr[j]) for j in self.jnt_ids]
    self.dof_adrs = [int(model.jnt_dofadr[j]) for j in self.jnt_ids]
    self.q_min = np.array([model.jnt_range[j, 0] for j in self.jnt_ids])
    self.q_max = np.array([model.jnt_range[j, 1] for j in self.jnt_ids])

  def canonical_seed(self, target_pos: np.ndarray) -> np.ndarray:
    """根据目标点 (x, y) 构造自然肘部向上、腕部朝下、4/6 轴归零的标准初值。"""
    q = READY_JOINTS.copy()
    q[0] = float(
        np.clip(
            np.arctan2(target_pos[1], target_pos[0]),
            self.q_min[0] + 0.02,
            self.q_max[0] - 0.02,
        )
    )
    return q

  def _solve_once(
      self,
      target_pos: np.ndarray,
      target_rot: np.ndarray,
      q_init: np.ndarray,
      max_iters: int = 100,
      pos_tol: float = 5e-4,
      rot_tol: float = 5e-3,
  ) -> tuple[np.ndarray, float, float]:
    q = np.asarray(q_init, dtype=np.float64).copy()
    jacp = np.zeros((3, self.model.nv), dtype=np.float64)
    jacr = np.zeros((3, self.model.nv), dtype=np.float64)
    damping = 0.025

    pos_err_norm = 1.0
    rot_err_norm = 1.0
    for _ in range(max_iters):
      for idx, adr in enumerate(self.qpos_adrs):
        self.data.qpos[adr] = q[idx]
      mujoco.mj_fwdPosition(self.model, self.data)

      cur_pos = self.data.site_xpos[self.site_id]
      cur_rot = self.data.site_xmat[self.site_id].reshape(3, 3)

      pos_err = target_pos - cur_pos
      rot_err = _rotmat_to_rotvec(target_rot @ cur_rot.T)
      pos_err_norm = float(np.linalg.norm(pos_err))
      rot_err_norm = float(np.linalg.norm(rot_err))
      if pos_err_norm < pos_tol and rot_err_norm < rot_tol:
        break

      mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
      J = np.vstack([jacp[:, self.dof_adrs], jacr[:, self.dof_adrs]])

      err = np.concatenate([pos_err, 0.55 * rot_err])
      JJt = J @ J.T + (damping**2) * np.eye(6)
      dq = J.T @ np.linalg.solve(JJt, err)

      q_step = np.clip(dq, -0.22, 0.22)
      q = np.clip(q + q_step, self.q_min + 1e-3, self.q_max - 1e-3)

    return q, pos_err_norm, rot_err_norm

  def solve(
      self,
      target_pos: np.ndarray,
      target_rot: np.ndarray | None = None,
      q_init: np.ndarray | None = None,
      max_iters: int = 100,
      pos_tol: float = 5e-4,
      rot_tol: float = 5e-3,
  ) -> tuple[np.ndarray, float, float]:
    """求解自然构型（不拧腕、不反折）的 6 轴关节角。"""
    target_pos = np.asarray(target_pos, dtype=np.float64)
    if target_rot is None:
      base_yaw = float(np.arctan2(target_pos[1], target_pos[0]))
      target_rot = top_down_rotation(base_yaw)

    seeds = [self.canonical_seed(target_pos)]
    if q_init is not None:
      q_in = np.asarray(q_init, dtype=np.float64)
      if abs(q_in[3]) < 0.6 and q_in[4] > 0.25:
        seeds.insert(0, q_in)

    best_q = seeds[0]
    best_pe = 1e9
    best_re = 1e9
    best_score = 1e9
    for seed in seeds:
      q_sol, pe, re = self._solve_once(
          target_pos, target_rot, seed, max_iters, pos_tol, rot_tol
      )
      twist_penalty = 0.0
      if abs(q_sol[3]) > 0.45:
        twist_penalty += 2.0 * abs(q_sol[3])
      if q_sol[4] < 0.15:
        twist_penalty += 2.0 * (0.15 - q_sol[4])
      score = pe * 100.0 + re * 10.0 + twist_penalty
      if score < best_score:
        best_q, best_pe, best_re, best_score = q_sol, pe, re, score
      if pe < 0.002 and re < 0.03 and twist_penalty == 0.0:
        break

    return best_q, best_pe, best_re


@dataclasses.dataclass
class PickTask:
  """单个物体的抓取放置任务目标。"""

  obj_name: str
  obj_xy: tuple[float, float]
  obj_half_height: float
  place_xy: tuple[float, float]
  zone_center: tuple[float, float] = scene_builder.WHITE_ZONE_CENTER
  zone_half: tuple[float, float] = scene_builder.WHITE_ZONE_HALF_SIZE


OverheadScanFn = Callable[[mujoco.MjData], list[PickTask]]
WristServoFn = Callable[[mujoco.MjData, str], tuple[float, float] | None]


class PickPlaceController:
  """视觉闭环抓取放置状态机（俯视扫描 + 腕部视觉伺服精对准 + 9 阶段抓放）。"""

  MAX_RETRIES = 2
  SAFE_HOVER_Z = 0.120

  def __init__(self, model: mujoco.MjModel):
    self.model = model
    self.ik = PiperIKSolver(model, site_name='grasp_pad')
    self.arm_jnt_qpos_adrs = self.ik.qpos_adrs
    self.j7_adr = int(
        model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'joint7')
        ]
    )
    self.act_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in ACTUATOR_NAMES
    ]

    self.queue: list[PickTask] = []
    self.current_task: PickTask | None = None
    self.stage: str = 'IDLE'
    self.stage_start_time: float = 0.0
    self.stage_duration: float = 0.8
    self.q_start: np.ndarray = HOME_JOINTS.copy()
    self.q_goal: np.ndarray = HOME_JOINTS.copy()
    self.g_start: float = GRIPPER_OPEN
    self.g_goal: float = GRIPPER_OPEN
    self.retries: int = 0
    self.results: dict[str, str] = {}
    self.last_status: str = 'Idle'

    # 视觉闭环回调与伺服统计
    self._overhead_scan_fn: OverheadScanFn | None = None
    self._wrist_servo_fn: WristServoFn | None = None
    self.last_wrist_corr_mm: float = 0.0
    self.vision_summary: str = 'Not scanned yet'

  @property
  def is_active(self) -> bool:
    return self.stage not in ('IDLE', 'DONE', 'FAILED')

  def start_tasks(
      self,
      tasks: list[PickTask],
      data: mujoco.MjData,
      wrist_servo_fn: WristServoFn | None = None,
  ) -> None:
    """用给定任务列表启动抓放（可选开启悬停腕部视觉伺服精对准）。"""
    self._overhead_scan_fn = None
    self._wrist_servo_fn = wrist_servo_fn
    self.queue = list(tasks)
    self.results = {t.obj_name: 'PENDING' for t in tasks}
    self.current_task = None
    self.retries = 0
    self._advance_next_task(data)

  def start_vision_workflow(
      self,
      data: mujoco.MjData,
      overhead_scan_fn: OverheadScanFn,
      wrist_servo_fn: WristServoFn | None = None,
  ) -> None:
    """启动完整视觉闭环：先避让镜头 -> 俯视扫描 -> 腕部视觉伺服 -> 抓放验收。"""
    self._overhead_scan_fn = overhead_scan_fn
    self._wrist_servo_fn = wrist_servo_fn
    self.queue = []
    self.results = {}
    self.current_task = None
    self.retries = 0
    self._enter_stage('VIEW_CLEAR', data, VIEW_CLEAR_JOINTS, GRIPPER_OPEN, 0.85)
    self.last_status = 'Clearing camera view for overhead scan...'

  def stop(self) -> None:
    self.queue.clear()
    self.current_task = None
    self._overhead_scan_fn = None
    self._wrist_servo_fn = None
    self.stage = 'IDLE'
    self.last_status = 'Stopped by user'

  def _read_arm_q(self, data: mujoco.MjData) -> np.ndarray:
    return np.array(
        [float(data.qpos[a]) for a in self.arm_jnt_qpos_adrs], dtype=np.float64
    )

  def _read_gripper(self, data: mujoco.MjData) -> float:
    return float(data.qpos[self.j7_adr])

  def _enter_stage(
      self,
      stage: str,
      data: mujoco.MjData,
      q_goal: np.ndarray,
      g_goal: float,
      duration: float,
  ) -> None:
    self.stage = stage
    self.stage_start_time = float(data.time)
    self.stage_duration = max(duration, 0.05)
    self.q_start = self._read_arm_q(data)
    self.q_goal = np.asarray(q_goal, dtype=np.float64).copy()
    self.g_start = self._read_gripper(data)
    self.g_goal = float(np.clip(g_goal, GRIPPER_CLOSED, GRIPPER_OPEN))

  def _solve_top_down(
      self, xy: tuple[float, float], z: float, q_seed: np.ndarray
  ) -> np.ndarray:
    target = np.array([xy[0], xy[1], z], dtype=np.float64)
    base_yaw = float(np.arctan2(xy[1], xy[0]))
    rot = top_down_rotation(base_yaw)
    q_sol, _, _ = self.ik.solve(target, target_rot=rot, q_init=q_seed)
    return q_sol

  def _advance_next_task(self, data: mujoco.MjData) -> None:
    if not self.queue:
      self.current_task = None
      self._enter_stage('RETURN_HOME', data, HOME_JOINTS, GRIPPER_OPEN, 0.85)
      self.last_status = 'Returning home to settle & verify...'
      return
    self.current_task = self.queue.pop(0)
    self.retries = 0
    self._begin_pre_grasp(data)

  def _begin_pre_grasp(self, data: mujoco.MjData) -> None:
    assert self.current_task is not None
    t = self.current_task
    q_cur = self._read_arm_q(data)
    q_hover = self._solve_top_down(t.obj_xy, self.SAFE_HOVER_Z, q_cur)
    self._enter_stage('PRE_GRASP', data, q_hover, GRIPPER_OPEN, 0.90)
    self.last_status = f'[{t.obj_name}] Hovering above object'

  def _begin_descend(self, data: mujoco.MjData) -> None:
    assert self.current_task is not None
    t = self.current_task
    q_cur = self._read_arm_q(data)
    z_grasp = max(t.obj_half_height + 0.002, 0.021)
    q_down = self._solve_top_down(t.obj_xy, z_grasp, q_cur)
    self._enter_stage('DESCEND', data, q_down, GRIPPER_OPEN, 0.72)
    self.last_status = f'[{t.obj_name}] Descending vertically'

  def _verify_all_results(self, data: mujoco.MjData) -> None:
    """在机械臂撤离且物体静止后，进行物理真值验收。"""
    passed = 0
    total = len(self.results)
    for obj_name in list(self.results.keys()):
      bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
      if bid >= 0 and scene_builder.is_object_in_white_zone(
          data.xpos[bid], obj_name
      ):
        self.results[obj_name] = 'PASS'
        passed += 1
      else:
        self.results[obj_name] = 'FAIL'
    self.stage = 'DONE' if passed == total and total > 0 else 'FAILED'
    self.last_status = f'Verified after settle: {passed}/{total} in white zone'

  def step(self, data: mujoco.MjData) -> tuple[np.ndarray, float] | None:
    """在每个仿真步调用，返回 (q_cmd, gripper_cmd)；空闲时返回 None。"""
    if not self.is_active:
      return None

    elapsed = float(data.time) - self.stage_start_time
    alpha = float(np.clip(elapsed / self.stage_duration, 0.0, 1.0))
    s = 0.5 - 0.5 * float(np.cos(np.pi * alpha))
    q_cmd = (1.0 - s) * self.q_start + s * self.q_goal
    g_cmd = (1.0 - s) * self.g_start + s * self.g_goal

    if alpha < 1.0:
      return q_cmd, g_cmd

    t = self.current_task
    q_cur = self._read_arm_q(data)

    if self.stage == 'VIEW_CLEAR':
      # 避让到位后停留 0.15s 稳定画面，再拍俯视图
      self._enter_stage(
          'VISION_SCAN', data, VIEW_CLEAR_JOINTS, GRIPPER_OPEN, 0.15
      )
      self.last_status = 'Scanning table with overhead camera...'

    elif self.stage == 'VISION_SCAN':
      tasks = (
          self._overhead_scan_fn(data)
          if self._overhead_scan_fn is not None
          else []
      )
      self._overhead_scan_fn = None
      if not tasks:
        self.stage = 'FAILED'
        self.last_status = 'Vision scan found no target or white zone'
      else:
        self.queue = list(tasks)
        self.results = {tk.obj_name: 'PENDING' for tk in tasks}
        self._advance_next_task(data)

    elif self.stage == 'PRE_GRASP':
      assert t is not None
      if self._wrist_servo_fn is not None:
        # 悬停稳住 0.12s 后调用 wrist_down 腕部相机精对准
        self._enter_stage('WRIST_SERVO', data, self.q_goal, GRIPPER_OPEN, 0.12)
        self.last_status = f'[{t.obj_name}] Eye-in-hand wrist alignment...'
      else:
        self._begin_descend(data)

    elif self.stage == 'WRIST_SERVO':
      assert t is not None
      refined = (
          self._wrist_servo_fn(data, t.obj_name)
          if self._wrist_servo_fn is not None
          else None
      )
      if refined is not None:
        dx = refined[0] - t.obj_xy[0]
        dy = refined[1] - t.obj_xy[1]
        corr_m = float(np.hypot(dx, dy))
        self.last_wrist_corr_mm = corr_m * 1000.0
        # 仅当修正量在合理范围内（0.5 mm ~ 40 mm）时执行精对准
        if 0.0005 < corr_m < 0.040:
          t.obj_xy = refined
          q_fine = self._solve_top_down(t.obj_xy, self.SAFE_HOVER_Z, q_cur)
          self._enter_stage('FINE_ALIGN', data, q_fine, GRIPPER_OPEN, 0.40)
          self.last_status = (
              f'[{t.obj_name}] Wrist IBVS corr {self.last_wrist_corr_mm:.1f}mm'
          )
        else:
          self._begin_descend(data)
      else:
        self.last_wrist_corr_mm = 0.0
        self._begin_descend(data)

    elif self.stage == 'FINE_ALIGN':
      self._begin_descend(data)

    elif self.stage == 'DESCEND':
      assert t is not None
      self._enter_stage('CLOSE', data, self.q_goal, GRIPPER_CLOSED, 0.75)
      self.last_status = f'[{t.obj_name}] Closing gripper'

    elif self.stage == 'CLOSE':
      assert t is not None
      g_now = self._read_gripper(data)
      if g_now < 0.010:
        if self.retries < self.MAX_RETRIES:
          self.retries += 1
          self.last_status = (
              f'[{t.obj_name}] Grasp missed (open={g_now*2000:.1f}mm),'
              f' retry {self.retries}'
          )
          self._begin_pre_grasp(data)
        else:
          self.results[t.obj_name] = 'FAIL'
          self.last_status = f'[{t.obj_name}] Grasp failed after retries'
          self._advance_next_task(data)
      else:
        q_lift = self._solve_top_down(t.obj_xy, self.SAFE_HOVER_Z, q_cur)
        self._enter_stage('LIFT', data, q_lift, GRIPPER_CLOSED, 0.72)
        self.last_status = (
            f'[{t.obj_name}] Grasp OK ({g_now*2000:.1f}mm), lifting'
        )

    elif self.stage == 'LIFT':
      assert t is not None
      g_now = self._read_gripper(data)
      if g_now < 0.010:
        if self.retries < self.MAX_RETRIES:
          self.retries += 1
          self.last_status = (
              f'[{t.obj_name}] Slipped during lift, retry {self.retries}'
          )
          self._begin_pre_grasp(data)
        else:
          self.results[t.obj_name] = 'FAIL'
          self.last_status = f'[{t.obj_name}] Slip failed after retries'
          self._advance_next_task(data)
      else:
        q_transit = self._solve_top_down(t.place_xy, self.SAFE_HOVER_Z, q_cur)
        self._enter_stage('TRANSIT', data, q_transit, GRIPPER_CLOSED, 0.95)
        self.last_status = f'[{t.obj_name}] Moving to white zone'

    elif self.stage == 'TRANSIT':
      assert t is not None
      z_place = scene_builder.WHITE_ZONE_TOP_Z + t.obj_half_height + 0.004
      q_place = self._solve_top_down(t.place_xy, z_place, q_cur)
      self._enter_stage('DESCEND_PLACE', data, q_place, GRIPPER_CLOSED, 0.72)
      self.last_status = f'[{t.obj_name}] Placing onto white zone'

    elif self.stage == 'DESCEND_PLACE':
      assert t is not None
      self._enter_stage('RELEASE', data, self.q_goal, GRIPPER_OPEN, 0.45)
      self.last_status = f'[{t.obj_name}] Releasing gently'

    elif self.stage == 'RELEASE':
      assert t is not None
      q_retreat = self._solve_top_down(t.place_xy, self.SAFE_HOVER_Z, q_cur)
      self._enter_stage('RETREAT', data, q_retreat, GRIPPER_OPEN, 0.60)
      self.last_status = f'[{t.obj_name}] Retreating vertically'

    elif self.stage == 'RETREAT':
      self._advance_next_task(data)

    elif self.stage == 'RETURN_HOME':
      self._enter_stage('SETTLE', data, HOME_JOINTS, GRIPPER_OPEN, 0.55)
      self.last_status = 'Waiting for objects to settle...'

    elif self.stage == 'SETTLE':
      self._verify_all_results(data)

    return self.q_start, self.g_start
