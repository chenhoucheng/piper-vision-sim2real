"""PiPER 机械臂实时相机视觉闭环 Studio 控制与 12 FPS 画中画预览面板。"""

import messages as user_messages
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.app import plugins as app_plugins

imgui = app_plugins.imgui

JOINT_SPECS = (
    ('Joint 1 (Base)', -2.618, 2.618),
    ('Joint 2 (Shoulder)', 0.0, 3.14),
    ('Joint 3 (Elbow)', -2.697, 0.0),
    ('Joint 4 (Forearm)', -1.832, 1.832),
    ('Joint 5 (Wrist P)', -1.22, 1.22),
    ('Joint 6 (Wrist R)', -3.14, 3.14),
)

PRESET_HOME = (0.0, 1.57, -1.3485, 0.0, 0.0, 0.0)
PRESET_READY = (0.0, 1.65, -1.10, 0.0, 0.90, 0.0)
OBJ_LABELS = ('Red Cube', 'Yellow Cylinder', 'Green Sphere')
STREAM_MODES = (
    ('Auto', 'auto'),
    ('Overhead', 'overhead'),
    ('Wrist', 'wrist'),
    ('Snapshot', 'snapshot'),
)


class ViewerPlugin(plugin.ViewerPlugin):
  """PiPER 相机视觉闭环控制、12 FPS 实时识别画中画与物理验收面板。"""

  joints: tuple[float, float, float, float, float, float] = (
      user_messages.HOME_JOINTS
  )
  gripper: float = user_messages.HOME_GRIPPER
  show_props: bool = True
  use_wrist_servo: bool = True
  stream_mode: str = 'auto'
  stream_overlay: bool = True
  random_seed: int = 1
  telemetry: user_messages.ArmTelemetry = user_messages.ArmTelemetry()
  window_open: bool = True
  bring_to_front_frames: int = 6

  # 实时相机纹理缓存（UpdateEvent 上传，BuildGuiEvent 渲染）
  pending_frame: user_messages.VisionFrameSnapshot | None = None
  tex_id: int = 0
  tex_w: int = 0
  tex_h: int = 0
  tex_caption: str = ''

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.joints = user_messages.HOME_JOINTS
      self.gripper = user_messages.HOME_GRIPPER
      self.telemetry = user_messages.ArmTelemetry()
      self.window_open = True
      self.bring_to_front_frames = 6
      self.pending_frame = None

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.ArmTelemetry) -> None:
    self.telemetry = snapshot

  @messages.handler
  def on_vision_frame(
      self, snapshot: user_messages.VisionFrameSnapshot
  ) -> None:
    if snapshot.width > 0 and snapshot.height > 0 and snapshot.rgba_bytes:
      self.pending_frame = snapshot

  @messages.handler
  def on_update(self, event: messages.UpdateEvent) -> None:
    del event
    frame = self.pending_frame
    if frame is not None and isinstance(
        frame, user_messages.VisionFrameSnapshot
    ):
      self.pending_frame = None
      try:
        self.tex_id = self.viewer.upload_image(
            self.tex_id, frame.rgba_bytes, frame.width, frame.height, 4
        )
        self.tex_w = frame.width
        self.tex_h = frame.height
        self.tex_caption = frame.caption
      except Exception:
        self.tex_id = 0

  def _send_target(self) -> None:
    self.viewer.send_to_sim(
        user_messages.ControlTarget(
            joints=self.joints,
            gripper=self.gripper,
        )
    )

  def _send_stream_config(self) -> None:
    self.viewer.send_to_sim(
        user_messages.CameraStreamConfig(
            mode=self.stream_mode,
            show_overlay=self.stream_overlay,
            fps=12.0,
        )
    )

  def _trigger_vision_pick(self, target: str) -> None:
    self.viewer.send_to_sim(
        user_messages.RunPickPlaceEvent(
            target=target,
            use_vision=True,
            use_wrist_servo=self.use_wrist_servo,
        )
    )

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event

    if not self.window_open:
      imgui.SetNextWindowPos(imgui.Vec2(16, 48), imgui.Cond.Always)
      expanded, _ = imgui.Begin('PiPER Launcher###PiPERLauncher', None)
      try:
        if expanded and imgui.Button('Open PiPER Vision Panel'):
          self.window_open = True
          self.bring_to_front_frames = 4
      finally:
        imgui.End()
      return

    t = (
        self.telemetry
        if isinstance(self.telemetry, user_messages.ArmTelemetry)
        else user_messages.ArmTelemetry()
    )

    if self.bring_to_front_frames > 0:
      self.bring_to_front_frames -= 1
      imgui.SetNextWindowPos(imgui.Vec2(20, 48), imgui.Cond.Always)
      imgui.SetNextWindowSize(imgui.Vec2(345, 620), imgui.Cond.Always)
      imgui.SetNextWindowCollapsed(False, imgui.Cond.Always)
      imgui.SetNextWindowFocus()
    else:
      imgui.SetNextWindowSize(imgui.Vec2(345, 620), imgui.Cond.FirstUseEver)

    expanded, self.window_open = imgui.Begin(
        'PiPER Pick & Place###PiPERControlWindow', self.window_open
    )
    try:
      if not expanded:
        return

      imgui.TextUnformatted(f'Stage: {t.stage}')
      imgui.TextUnformatted(f'Status: {t.status_text}')
      imgui.TextUnformatted(f'Vision: {t.vision_summary}')
      imgui.TextUnformatted(
          f'Wrist IBVS Corr: {t.last_wrist_corr_mm:.1f} mm  |'
          f'  Grip: {t.gripper_mm:.1f} mm'
      )

      imgui.Separator()
      imgui.TextUnformatted('Camera-Only Vision Pick -> White Zone:')
      if imgui.Button('Vision Pick ALL 3 (Camera Only)'):
        self._trigger_vision_pick('all')
      imgui.SameLine()
      if imgui.Button('Stop'):
        self.viewer.send_to_sim(user_messages.StopTaskEvent())

      if imgui.Button('Vision Red'):
        self._trigger_vision_pick('red_cube')
      imgui.SameLine()
      if imgui.Button('Vision Yellow'):
        self._trigger_vision_pick('yellow_cylinder')
      imgui.SameLine()
      if imgui.Button('Vision Green'):
        self._trigger_vision_pick('green_sphere')

      _, self.use_wrist_servo = imgui.Checkbox(
          'Enable Wrist Eye-in-Hand Servo', self.use_wrist_servo
      )

      if imgui.Button('Randomize Objects'):
        self.random_seed += 1
        self.viewer.send_to_sim(
            user_messages.ResetPoseEvent(
                joints=PRESET_HOME,
                gripper=0.035,
                randomize_objects=True,
                seed=self.random_seed,
            )
        )
      imgui.SameLine()
      if imgui.Button('Reset Default'):
        self.joints = PRESET_HOME
        self.gripper = 0.035
        self.viewer.send_to_sim(
            user_messages.ResetPoseEvent(
                joints=PRESET_HOME,
                gripper=0.035,
                randomize_objects=False,
            )
        )

      # 实时同步画中画相机控制与显示区
      imgui.Separator()
      imgui.TextUnformatted(f'Live Camera Feed (mode: {self.stream_mode}):')
      for idx, (label, mode_val) in enumerate(STREAM_MODES):
        if idx > 0:
          imgui.SameLine()
        btn_label = f'[{label}]' if self.stream_mode == mode_val else label
        if imgui.Button(btn_label):
          self.stream_mode = mode_val
          self._send_stream_config()

      ov_changed, self.stream_overlay = imgui.Checkbox(
          'OpenCV Live Overlay', self.stream_overlay
      )
      if ov_changed:
        self._send_stream_config()

      if self.tex_id > 0 and self.tex_w > 0 and self.tex_h > 0:
        imgui.TextUnformatted(self.tex_caption)
        imgui.Image(
            self.tex_id, imgui.Vec2(float(self.tex_w), float(self.tex_h))
        )
      else:
        imgui.TextUnformatted('Waiting for camera frame...')

      imgui.Separator()
      imgui.TextUnformatted('White Zone Verification (Live Physics):')
      for label, ok in zip(OBJ_LABELS, t.in_white_zone):
        state_str = 'IN WHITE ZONE' if ok else 'Pending'
        imgui.TextUnformatted(f'  {label:16s}: {state_str}')

      imgui.Separator()
      if imgui.CollapsingHeader('Manual Joint Control'):
        if imgui.Button('Home Pose'):
          self.joints = PRESET_HOME
          self.gripper = 0.035
          self._send_target()
        imgui.SameLine()
        if imgui.Button('Ready Pose'):
          self.joints = PRESET_READY
          self.gripper = 0.035
          self._send_target()

        joints_list = list(self.joints)
        changed = False
        for i, (label, lo, hi) in enumerate(JOINT_SPECS):
          j_changed, val = imgui.SliderFloat(label, joints_list[i], lo, hi)
          if j_changed:
            joints_list[i] = float(val)
            changed = True
        grip_changed, grip_mm = imgui.SliderFloat(
            'Gripper (mm)', self.gripper * 2000.0, 0.0, 70.0
        )
        if grip_changed:
          self.gripper = float(grip_mm) / 2000.0
          changed = True
        if changed:
          self.joints = tuple(joints_list)
          self._send_target()

      imgui.Separator()
      props_changed, self.show_props = imgui.Checkbox(
          'Show Grasp Objects', self.show_props
      )
      if props_changed:
        self.viewer.send_to_sim(
            user_messages.SceneConfig(show_props=self.show_props)
        )
      imgui.SameLine()
      if imgui.Button('Bake to scene.xml'):
        self.viewer.send_to_sim(user_messages.BakeEvent())
    finally:
      imgui.End()
