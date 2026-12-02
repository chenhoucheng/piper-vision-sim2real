"""PiPER 机械臂实时相机视觉闭环抓取仿真插件（支持 12 FPS 实时画中画推流）。"""

import os
import time

import cv2
import ik_pick_place
import messages as user_messages
import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np
import scene_builder
import vision_perception

SCENE_XML = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'scene.xml'
)

PREVIEW_W = 240
PREVIEW_H = 180
CAM_W = 320
CAM_H = 240

# 在 Auto 模式下切换到腕部第一视角的任务阶段
WRIST_VIEW_STAGES = frozenset((
    'PRE_GRASP',
    'WRIST_SERVO',
    'FINE_ALIGN',
    'DESCEND',
    'CLOSE',
    'LIFT',
    'TRANSIT',
    'DESCEND_PLACE',
    'RELEASE',
    'RETREAT',
))


class SimPlugin(plugin.SimPlugin):
  """管理 PiPER 场景、12 FPS 实时视觉画中画、腕部伺服与 9 阶段抓放。"""

  show_props: bool = True
  target_joints: tuple[float, float, float, float, float, float] = (
      user_messages.HOME_JOINTS
  )
  target_gripper: float = user_messages.HOME_GRIPPER
  object_positions: dict[str, tuple[float, float]] | None = None
  object_yaws: dict[str, float] | None = None

  # 实时画中画流配置
  stream_mode: str = 'auto'  # 'auto' | 'overhead' | 'wrist' | 'snapshot'
  stream_overlay: bool = True
  stream_fps: float = 12.0
  last_stream_wall_t: float = 0.0

  spec: mujoco.MjSpec | None = None
  controller: ik_pick_place.PickPlaceController | None = None
  renderer: mujoco.Renderer | None = None
  pending_event: user_messages.RunPickPlaceEvent | None = None
  reset_requested: bool = True
  initialized_once: bool = False
  vision_summary: str = 'Live camera ready. Click Vision Pick to run.'

  def build_spec(self) -> mujoco.MjSpec:
    return scene_builder.build_piper_pick_place_spec(
        show_props=self.show_props,
        object_positions=self.object_positions,
        object_yaws=self.object_yaws,
    )

  def _close_renderer(self) -> None:
    if self.renderer is not None:
      try:
        self.renderer.close()
      except Exception:
        pass
      self.renderer = None

  def _ensure_renderer(self, model: mujoco.MjModel) -> mujoco.Renderer:
    if self.renderer is None:
      self.renderer = mujoco.Renderer(model, height=CAM_H, width=CAM_W)
    return self.renderer

  def _render_camera_rgb(
      self, model: mujoco.MjModel, data: mujoco.MjData, camera: str
  ) -> np.ndarray:
    """渲染指定相机画面，隐藏虚拟调试 site（模拟真实物理摄像头）。"""
    renderer = self._ensure_renderer(model)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    renderer.update_scene(data, camera=camera, scene_option=opt)
    return renderer.render()

  def _publish_preview(self, rgb_image: np.ndarray, caption: str) -> None:
    """缩放 RGB 画面为 240x180 RGBA 推送至 Studio 面板实时显示。"""
    resized = cv2.resize(
        rgb_image, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA
    )
    rgba = cv2.cvtColor(resized, cv2.COLOR_RGB2RGBA)
    self.handle.send_to_viewer(
        user_messages.VisionFrameSnapshot(
            width=PREVIEW_W,
            height=PREVIEW_H,
            rgba_bytes=rgba.tobytes(),
            caption=caption,
        )
    )

  def _stream_live_camera(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    """按固定帧率持续渲染并推送实时画中画（不卡顿主仿真）。"""
    if self.stream_mode == 'snapshot':
      return
    now = time.monotonic()
    min_dt = 1.0 / max(1.0, float(self.stream_fps))
    if now - self.last_stream_wall_t < min_dt:
      return
    self.last_stream_wall_t = now

    stage = self.controller.stage if self.controller is not None else 'IDLE'
    active_obj = (
        self.controller.current_task.obj_name
        if (
            self.controller is not None
            and self.controller.current_task is not None
        )
        else None
    )

    if self.stream_mode == 'overhead':
      cam = 'overhead'
    elif self.stream_mode == 'wrist':
      cam = 'wrist_down'
    else:
      # Auto 模式：抓取执行阶段看腕部第一视角，待命/扫描/回位看俯视全景
      cam = 'wrist_down' if stage in WRIST_VIEW_STAGES else 'overhead'

    rgb = self._render_camera_rgb(model, data, cam)

    if not self.stream_overlay:
      self._publish_preview(rgb, f'LIVE [{cam}]  t={data.time:.1f}s')
      return

    if cam == 'overhead':
      zone_xy, det_objs, annotated = (
          vision_perception.detect_scene_from_overhead_rgb(
              rgb, model, data, cam_name='overhead', return_annotated=True
          )
      )
      zone_tag = 'Zone OK' if zone_xy is not None else 'Zone --'
      caption = (
          f'LIVE Overhead | {zone_tag} | {len(det_objs)} objs'
          f' | {self.stream_fps:.0f}fps'
      )
      self._publish_preview(annotated, caption)
    else:
      # 腕部视角：若有当前抓取目标则追踪该目标，否则默认叠加追踪画面内物体
      target_name = active_obj or 'red_cube'
      refined_xy, annotated = vision_perception.detect_object_from_wrist_rgb(
          rgb, model, data, target_name, cam_name='wrist_down'
      )
      if active_obj is not None:
        lock_tag = 'LOCKED' if refined_xy is not None else 'SEARCH'
        caption = f'LIVE Wrist [{active_obj}] {lock_tag} | {stage}'
      else:
        caption = f'LIVE Wrist (wrist_down) | {stage}'
      self._publish_preview(annotated, caption)

  def _apply_pose_to_data(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> None:
    mujoco.mj_resetData(model, data)
    for name, val in zip(ik_pick_place.ARM_JOINT_NAMES, self.target_joints):
      jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
      if jnt_id >= 0:
        data.qpos[model.jnt_qposadr[jnt_id]] = val
    j7 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'joint7')
    j8 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'joint8')
    if j7 >= 0:
      data.qpos[model.jnt_qposadr[j7]] = self.target_gripper
    if j8 >= 0:
      data.qpos[model.jnt_qposadr[j8]] = -self.target_gripper
    self._write_ctrl(model, data)
    mujoco.mj_forward(model, data)

  def _write_ctrl(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
    targets = (*self.target_joints, self.target_gripper)
    for name, val in zip(ik_pick_place.ACTUATOR_NAMES, targets):
      act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
      if act_id >= 0:
        data.ctrl[act_id] = val

  def _run_overhead_scan(
      self, model: mujoco.MjModel, data: mujoco.MjData, target: str
  ) -> list[ik_pick_place.PickTask]:
    """用俯视相机纯 RGB 图像 + OpenCV 定位白色区域与待抓物体（零仿真真值依赖）。"""
    rgb = self._render_camera_rgb(model, data, 'overhead')
    zone_xy, det_objs, annotated_rgb = (
        vision_perception.detect_scene_from_overhead_rgb(
            rgb, model, data, cam_name='overhead', return_annotated=True
        )
    )
    found_names = ', '.join(det_objs.keys()) if det_objs else 'none'
    if zone_xy is None:
      self.vision_summary = (
          f'Overhead: white zone NOT found (objs: {found_names})'
      )
      self._publish_preview(annotated_rgb, 'Overhead Scan: White Zone Missing')
      return []

    self.vision_summary = (
        f'Overhead OK: zone=({zone_xy[0]:.2f},{zone_xy[1]:.2f}),'
        f' found {len(det_objs)} obj'
    )
    self._publish_preview(
        annotated_rgb, f'Overhead Scan OK ({len(det_objs)} objects found)'
    )
    self.last_stream_wall_t = time.monotonic()

    names = (
        list(scene_builder.OBJECT_ORDER) if target == 'all' else [target]
    )
    tasks: list[ik_pick_place.PickTask] = []
    for obj_name in names:
      if obj_name not in det_objs:
        continue
      cfg = scene_builder.OBJECT_SPECS[obj_name]
      ox, oy = cfg['place_offset']
      tasks.append(
          ik_pick_place.PickTask(
              obj_name=obj_name,
              obj_xy=det_objs[obj_name],
              obj_half_height=cfg['half_height'],
              place_xy=(zone_xy[0] + ox, zone_xy[1] + oy),
              zone_center=zone_xy,
          )
      )
    return tasks

  def _run_wrist_servo(
      self, model: mujoco.MjModel, data: mujoco.MjData, obj_name: str
  ) -> tuple[float, float] | None:
    """用 wrist_down 眼在手上相机拍摄悬停下方目标，精修 XY 抓取坐标。"""
    rgb = self._render_camera_rgb(model, data, 'wrist_down')
    refined_xy, annotated_rgb = (
        vision_perception.detect_object_from_wrist_rgb(
            rgb, model, data, obj_name, cam_name='wrist_down'
        )
    )
    if refined_xy is not None:
      self._publish_preview(
          annotated_rgb,
          f'Wrist IBVS [{obj_name}]: ({refined_xy[0]:.3f}, {refined_xy[1]:.3f})',
      )
    else:
      self._publish_preview(
          annotated_rgb, f'Wrist IBVS [{obj_name}]: target not in FOV'
      )
    self.last_stream_wall_t = time.monotonic()
    return refined_xy

  def _build_tasks_direct(
      self, model: mujoco.MjModel, data: mujoco.MjData, target: str
  ) -> list[ik_pick_place.PickTask]:
    names = (
        list(scene_builder.OBJECT_ORDER) if target == 'all' else [target]
    )
    wx, wy = scene_builder.WHITE_ZONE_CENTER
    tasks: list[ik_pick_place.PickTask] = []
    for obj_name in names:
      if obj_name not in scene_builder.OBJECT_SPECS:
        continue
      bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
      if bid < 0:
        continue
      pos = data.xpos[bid].copy()
      cfg = scene_builder.OBJECT_SPECS[obj_name]
      ox, oy = cfg['place_offset']
      tasks.append(
          ik_pick_place.PickTask(
              obj_name=obj_name,
              obj_xy=(float(pos[0]), float(pos[1])),
              obj_half_height=cfg['half_height'],
              place_xy=(wx + ox, wy + oy),
          )
      )
    return tasks

  def _dispatch_pick_event(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      ev: user_messages.RunPickPlaceEvent,
  ) -> None:
    assert self.controller is not None
    wrist_fn = (
        (lambda d, name: self._run_wrist_servo(model, d, name))
        if ev.use_wrist_servo
        else None
    )
    if ev.use_vision:
      self.controller.start_vision_workflow(
          data,
          overhead_scan_fn=lambda d: self._run_overhead_scan(
              model, d, ev.target
          ),
          wrist_servo_fn=wrist_fn,
      )
    else:
      self.vision_summary = 'Open-loop mode (direct sim coordinates)'
      tasks = self._build_tasks_direct(model, data, ev.target)
      if tasks:
        self.controller.start_tasks(tasks, data, wrist_servo_fn=wrist_fn)

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    self.spec = self.build_spec()
    self.handle.set_model(self.spec, watch=[scene_builder.PIPER_XML])
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    self._close_renderer()
    self.last_stream_wall_t = 0.0
    self.controller = ik_pick_place.PickPlaceController(event.model)
    if self.reset_requested or not self.initialized_once:
      self.reset_requested = False
      self.initialized_once = True
      self._apply_pose_to_data(event.model, event.data)
    if self.pending_event is not None:
      ev = self.pending_event
      self.pending_event = None
      self._dispatch_pick_event(event.model, event.data, ev)
    # 立即推送首帧实时画面，打开面板就能看到同步图像
    self._stream_live_camera(event.model, event.data)

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self._close_renderer()
      self.last_stream_wall_t = 0.0
      self.controller = None
      self.pending_event = None
      self.reset_requested = True
      self.handle.reload()

  @messages.handler
  def on_exit(self, event: messages.ExitEvent) -> None:
    del event
    self._close_renderer()

  @messages.handler
  def on_scene_config(self, snapshot: user_messages.SceneConfig) -> None:
    self.show_props = snapshot.show_props
    self.reset_requested = True
    self.handle.reload()

  @messages.handler
  def on_camera_stream_config(
      self, snapshot: user_messages.CameraStreamConfig
  ) -> None:
    self.stream_mode = snapshot.mode
    self.stream_overlay = snapshot.show_overlay
    self.stream_fps = float(np.clip(snapshot.fps, 2.0, 20.0))
    self.last_stream_wall_t = 0.0

  @messages.handler
  def on_control_target(self, snapshot: user_messages.ControlTarget) -> None:
    if self.controller is not None and self.controller.is_active:
      self.controller.stop()
    self.target_joints = snapshot.joints
    self.target_gripper = snapshot.gripper

  @messages.handler
  def on_run_pick_place(self, event: user_messages.RunPickPlaceEvent) -> None:
    self.pending_event = event

  @messages.handler
  def on_stop_task(self, event: user_messages.StopTaskEvent) -> None:
    del event
    self.pending_event = None
    if self.controller is not None:
      self.controller.stop()

  @messages.handler
  def on_reset_pose(self, event: user_messages.ResetPoseEvent) -> None:
    self.pending_event = None
    if self.controller is not None:
      self.controller.stop()
    self.target_joints = event.joints
    self.target_gripper = event.gripper
    if event.randomize_objects:
      rng = np.random.default_rng(event.seed)
      self.object_positions, self.object_yaws = (
          scene_builder.sample_random_object_poses(rng)
      )
    else:
      self.object_positions = None
      self.object_yaws = None
    self.vision_summary = 'Scene reset. Live camera active.'
    self.reset_requested = True
    self.handle.reload()

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    with open(SCENE_XML, 'w', encoding='utf-8') as f:
      f.write(self.spec.to_xml())
    self.handle.dispatch(messages.LoadModelEvent(path=SCENE_XML))

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    if self.controller is None:
      self.controller = ik_pick_place.PickPlaceController(event.model)

    if self.pending_event is not None:
      ev = self.pending_event
      self.pending_event = None
      self._dispatch_pick_event(event.model, event.data, ev)

    if self.controller.is_active:
      cmd = self.controller.step(event.data)
      if cmd is not None:
        q_cmd, g_cmd = cmd
        self.target_joints = tuple(float(v) for v in q_cmd)
        self.target_gripper = float(g_cmd)

    self._write_ctrl(event.model, event.data)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    model = event.model
    data = event.data

    # 实时推送 12 FPS 画中画视觉画面
    self._stream_live_camera(model, data)

    qpos_vals = []
    for name in ik_pick_place.ARM_JOINT_NAMES:
      jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
      qpos_vals.append(
          float(data.qpos[model.jnt_qposadr[jnt_id]]) if jnt_id >= 0 else 0.0
      )

    j7 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'joint7')
    gripper_mm = (
        float(data.qpos[model.jnt_qposadr[j7]]) * 2000.0 if j7 >= 0 else 0.0
    )

    pad_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'grasp_pad')
    if pad_id >= 0:
      pad = data.site_xpos[pad_id].copy()
      tcp_pos = (float(pad[0]), float(pad[1]), float(pad[2]))
    else:
      tcp_pos = (0.0, 0.0, 0.0)

    in_zone = []
    for obj_name in scene_builder.OBJECT_ORDER:
      bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
      ok = (
          scene_builder.is_object_in_white_zone(data.xpos[bid], obj_name)
          if bid >= 0
          else False
      )
      in_zone.append(ok)

    stage = self.controller.stage if self.controller is not None else 'IDLE'
    status_text = (
        self.controller.last_status if self.controller is not None else 'Idle'
    )
    wrist_corr = (
        self.controller.last_wrist_corr_mm
        if self.controller is not None
        else 0.0
    )

    self.handle.send_to_viewer(
        user_messages.ArmTelemetry(
            sim_time=float(data.time),
            qpos=tuple(qpos_vals),
            gripper_mm=gripper_mm,
            tcp_pos=tcp_pos,
            stage=stage,
            status_text=status_text,
            vision_summary=self.vision_summary,
            last_wrist_corr_mm=wrist_corr,
            in_white_zone=(in_zone[0], in_zone[1], in_zone[2]),
        )
    )
