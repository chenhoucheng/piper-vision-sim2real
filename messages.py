"""仿真线程（sim_plugin.py）与界面线程（viewer_plugin.py）的共享消息定义。"""

import dataclasses
from mujoco.studio import messages

HOME_JOINTS = (0.0, 1.57, -1.3485, 0.0, 0.0, 0.0)
HOME_GRIPPER = 0.035


@dataclasses.dataclass(frozen=True)
class SceneConfig(messages.Snapshot):
  """界面 -> 仿真：场景配置变更。"""

  show_props: bool = True


@dataclasses.dataclass(frozen=True)
class CameraStreamConfig(messages.Snapshot):
  """界面 -> 仿真：左侧小窗实时相机流模式与叠加层开关。"""

  # mode 可选：'auto' | 'overhead' | 'wrist' | 'snapshot'
  mode: str = 'auto'
  show_overlay: bool = True  # 是否在实时画面上叠加 OpenCV 识别框与准星
  fps: float = 12.0


@dataclasses.dataclass(frozen=True)
class ControlTarget(messages.Snapshot):
  """界面 -> 仿真：手动关节与夹爪目标指令（会中止当前自动任务）。"""

  joints: tuple[float, float, float, float, float, float] = HOME_JOINTS
  gripper: float = HOME_GRIPPER


@dataclasses.dataclass(frozen=True)
class RunPickPlaceEvent(messages.Event):
  """界面 -> 仿真：触发自动抓取放置任务。"""

  # target 可选：'red_cube' | 'yellow_cylinder' | 'green_sphere' | 'all'
  target: str = 'all'
  use_vision: bool = True
  use_wrist_servo: bool = True


@dataclasses.dataclass(frozen=True)
class StopTaskEvent(messages.Event):
  """界面 -> 仿真：立即停止当前自动任务。"""


@dataclasses.dataclass(frozen=True)
class ResetPoseEvent(messages.Event):
  """界面 -> 仿真：重置机械臂与物体（可选择随机化物体位置）。"""

  joints: tuple[float, float, float, float, float, float] = HOME_JOINTS
  gripper: float = HOME_GRIPPER
  randomize_objects: bool = False
  seed: int = 0


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """界面 -> 仿真：将当前场景导出为 scene.xml。"""


@dataclasses.dataclass(frozen=True)
class VisionFrameSnapshot(messages.Snapshot):
  """仿真 -> 界面：相机画面与 OpenCV 检测标注预览图（RGBA 字节）。"""

  width: int = 0
  height: int = 0
  rgba_bytes: bytes = b''
  caption: str = ''


@dataclasses.dataclass(frozen=True)
class ArmTelemetry(messages.Snapshot):
  """仿真 -> 界面：机械臂姿态、视觉闭环阶段与物理验收状态。"""

  sim_time: float = 0.0
  qpos: tuple[float, float, float, float, float, float] = HOME_JOINTS
  gripper_mm: float = 70.0
  tcp_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
  stage: str = 'IDLE'
  status_text: str = 'Idle'
  vision_summary: str = 'Click Vision Pick to scan with camera'
  last_wrist_corr_mm: float = 0.0
  in_white_zone: tuple[bool, bool, bool] = (False, False, False)
