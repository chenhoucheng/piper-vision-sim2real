"""PiPER 抓取放置场景构建模块（由 MuJoCo Studio 与离线视觉压测共用）。"""

import os
from pathlib import Path

import mujoco
import numpy as np

# The installed model resolves its own meshes relative to the MJCF.
DEFAULT_PIPER_XML = Path(__file__).resolve().parent / 'models' / 'piper' / 'piper.xml'

# 白色放置区几何参数（中心、半长宽、顶面高度）
WHITE_ZONE_CENTER = (0.20, -0.22)
WHITE_ZONE_HALF_SIZE = (0.085, 0.085)  # 17 cm x 17 cm
WHITE_ZONE_HALF_THICKNESS = 0.002
WHITE_ZONE_TOP_Z = WHITE_ZONE_HALF_THICKNESS * 2.0  # 0.004 m

# 三个待抓物体的元数据（几何尺寸、半高、初始默认位置、放置区内的相对落点）
OBJECT_SPECS = {
    'red_cube': {
        'label': 'Red Cube',
        'geom_type': mujoco.mjtGeom.mjGEOM_BOX,
        'size': (0.020, 0.020, 0.020),
        'half_height': 0.020,
        'default_xy': (0.31, 0.08),
        'place_offset': (-0.044, 0.036),
        'rgba': (0.90, 0.22, 0.18, 1.0),
        'mass': 0.050,
        'condim': 4,
        'friction': (1.8, 0.02, 0.01),
    },
    'yellow_cylinder': {
        'label': 'Yellow Cylinder',
        'geom_type': mujoco.mjtGeom.mjGEOM_CYLINDER,
        'size': (0.018, 0.025, 0.0),
        'half_height': 0.025,
        'default_xy': (0.31, -0.02),
        'place_offset': (0.044, 0.036),
        'rgba': (0.96, 0.78, 0.05, 1.0),
        'mass': 0.050,
        'condim': 4,
        'friction': (1.8, 0.02, 0.01),
    },
    'green_sphere': {
        'label': 'Green Sphere',
        'geom_type': mujoco.mjtGeom.mjGEOM_SPHERE,
        'size': (0.021, 0.0, 0.0),
        'half_height': 0.021,
        'default_xy': (0.24, 0.13),
        'place_offset': (0.000, -0.040),
        'rgba': (0.16, 0.76, 0.32, 1.0),
        'mass': 0.045,
        # condim=6 开启滚动与扭转摩擦，防止绿色球体放下后滚出白色区域
        'condim': 6,
        'friction': (1.8, 0.03, 0.015),
    },
}

OBJECT_ORDER = ('red_cube', 'yellow_cylinder', 'green_sphere')


def build_piper_pick_place_spec(
    show_props: bool = True,
    object_positions: dict[str, tuple[float, float]] | None = None,
    object_yaws: dict[str, float] | None = None,
    friction_scale: float = 1.0,
    mass_scale: float = 1.0,
) -> mujoco.MjSpec:
  """构建包含 PiPER 机械臂、白色放置区和三种待抓物体的 MuJoCo 场景。"""
  spec = mujoco.MjSpec()
  spec.modelname = 'piper_pick_place_white_zone'
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 10.0

  # 初始视角对准机械臂与前方/右侧工作区
  spec.stat.center = [0.20, -0.04, 0.18]
  spec.stat.extent = 0.65

  spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
  spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
  spec.visual.headlight.specular = [0.08, 0.08, 0.08]
  spec.visual.rgba.haze = [0.15, 0.25, 0.35, 1.0]
  spec.visual.global_.azimuth = 135
  spec.visual.global_.elevation = -24
  spec.visual.global_.offwidth = 640
  spec.visual.global_.offheight = 480

  # 天空盒与深灰蓝网格地面（与白色放置区、红/黄/绿物体形成高对比度）
  spec.add_texture(
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.28, 0.45, 0.65],
      rgb2=[0.05, 0.08, 0.12],
      width=512,
      height=3072,
  )
  spec.add_texture(
      name='groundplane',
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.20, 0.24, 0.30],
      rgb2=[0.15, 0.19, 0.24],
      markrgb=[0.50, 0.55, 0.60],
      width=300,
      height=300,
  )
  ground_mat = spec.add_material(
      name='groundplane', texrepeat=[6, 6], texuniform=True, reflectance=0.10
  )
  ground_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'groundplane'

  spec.default.geom.friction = [1.2, 0.02, 0.01]
  spec.default.geom.condim = 6

  world = spec.worldbody
  world.add_light(
      name='top_light',
      pos=[0.25, -0.05, 1.8],
      dir=[0.0, 0.0, -1.0],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
  )
  world.add_geom(
      name='floor',
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.05],
      material='groundplane',
      condim=6,
      friction=[1.2, 0.03, 0.015],
  )

  # 相机 1：斜俯视总览视角（适合 3D 观察与录屏）
  world.add_camera(
      name='overview',
      pos=[0.78, -0.58, 0.56],
      xyaxes=[0.60, 0.80, 0.0, -0.36, 0.27, 0.89],
      fovy=48,
  )
  # 相机 2：垂直向下俯视相机（供 OpenCV 视觉定位白色区域与待抓物体）
  # xyaxes=[0, 1, 0, -1, 0, 0] 使相机光轴严格指向世界 -Z（向下）
  world.add_camera(
      name='overhead',
      pos=[0.24, -0.04, 0.85],
      xyaxes=[0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
      fovy=52,
  )

  # 挂载本地 PiPER 机械臂模型
  model_path = Path(os.environ.get('PIPER_MODEL_XML', str(DEFAULT_PIPER_XML))).expanduser()
  if not model_path.is_file():
    raise FileNotFoundError(f'Set PIPER_MODEL_XML to a compatible PiPER MJCF: {model_path}')
  piper_spec = mujoco.MjSpec.from_file(str(model_path))
  # 清除子模型原有 keyframe，避免加入自由物体后自由度数量不匹配
  for key in list(piper_spec.keys):
    piper_spec.delete(key)

  # 在 link6 上添加精确对准指腹碰撞面中心的 grasp_pad 位点（z_link6=0.118m）
  # 以及垂直向下俯视指尖区域的眼在手上相机 wrist_down（供悬停视觉伺服精对准）
  link6_body = piper_spec.body('link6')
  if link6_body is not None:
    link6_body.add_site(
        name='grasp_pad',
        pos=[0.0, 0.0, 0.118],
        size=[0.004, 0.004, 0.004],
        rgba=[0.1, 0.9, 1.0, 0.8],
        group=2,
    )
    link6_body.add_camera(
        name='wrist_down',
        pos=[0.048, 0.0, 0.055],
        quat=[0.0, 1.0, 0.0, 0.0],
        fovy=64,
    )

  arm_mount = world.add_frame(name='piper_mount', pos=[0.0, 0.0, 0.0])
  spec.attach(piper_spec, frame=arm_mount, prefix='')

  # 白色放置区域（带深色外框装饰线，便于肉眼观察与视觉分割）
  wx, wy = WHITE_ZONE_CENTER
  hx, hy = WHITE_ZONE_HALF_SIZE
  hz = WHITE_ZONE_HALF_THICKNESS
  world.add_geom(
      name='white_zone_border',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[wx, wy, hz * 0.5],
      size=[hx + 0.008, hy + 0.008, hz * 0.5],
      rgba=[0.08, 0.10, 0.14, 1.0],
      contype=0,
      conaffinity=0,
  )
  world.add_geom(
      name='white_zone',
      type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[wx, wy, hz],
      size=[hx, hy, hz],
      rgba=[0.98, 0.98, 0.98, 1.0],
      condim=6,
      friction=[1.5, 0.03, 0.015],
  )

  # 待抓物体：红色方块、黄色圆柱、绿色球体
  if show_props:
    for name in OBJECT_ORDER:
      cfg = OBJECT_SPECS[name]
      xy = (
          object_positions[name]
          if object_positions and name in object_positions
          else cfg['default_xy']
      )
      yaw = (
          float(object_yaws[name])
          if object_yaws and name in object_yaws
          else 0.0
      )
      quat = [float(np.cos(yaw / 2.0)), 0.0, 0.0, float(np.sin(yaw / 2.0))]
      body = world.add_body(
          name=name,
          pos=[float(xy[0]), float(xy[1]), cfg['half_height'] + 0.001],
          quat=quat,
      )
      body.add_freejoint(name=f'{name}_free')
      fric = [f * friction_scale for f in cfg['friction']]
      body.add_geom(
          name=f'{name}_geom',
          type=cfg['geom_type'],
          size=list(cfg['size']),
          rgba=list(cfg['rgba']),
          mass=cfg['mass'] * mass_scale,
          condim=cfg['condim'],
          friction=fric,
      )

  return spec


def sample_random_object_poses(
    rng: np.random.Generator,
) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
  """在 PiPER 舒适工作空间内为三个物体采样无碰撞的随机位置与偏航角。"""
  positions: dict[str, tuple[float, float]] = {}
  yaws: dict[str, float] = {}
  min_dist = 0.075  # 物体中心间距至少 7.5 cm，确保夹爪有足够张开空间

  # 合法抓取区：位于机械臂正前/左前方，避开底座与右侧白色放置区
  for name in OBJECT_ORDER:
    for _ in range(200):
      x = float(rng.uniform(0.22, 0.35))
      y = float(rng.uniform(-0.04, 0.18))
      r = float(np.hypot(x, y))
      if not (0.23 <= r <= 0.38):
        continue
      # 避开白色放置区边缘
      wx, wy = WHITE_ZONE_CENTER
      hx, hy = WHITE_ZONE_HALF_SIZE
      if abs(x - wx) < hx + 0.05 and abs(y - wy) < hy + 0.05:
        continue
      if all(np.hypot(x - ox, y - oy) >= min_dist for ox, oy in positions.values()):
        positions[name] = (x, y)
        yaws[name] = float(rng.uniform(-np.pi / 2, np.pi / 2))
        break
    else:
      positions[name] = OBJECT_SPECS[name]['default_xy']
      yaws[name] = 0.0
  return positions, yaws


def is_object_in_white_zone(
    pos: np.ndarray,
    obj_name: str,
    zone_center: tuple[float, float] = WHITE_ZONE_CENTER,
    zone_half: tuple[float, float] = WHITE_ZONE_HALF_SIZE,
    margin: float = 0.005,
) -> bool:
  """物理验收判定：检查静止后物体质心是否稳稳落在白色区域内且未跌落。"""
  wx, wy = zone_center
  hx, hy = zone_half
  expected_z = WHITE_ZONE_TOP_Z + OBJECT_SPECS[obj_name]['half_height']
  in_x = abs(float(pos[0]) - wx) <= (hx - margin)
  in_y = abs(float(pos[1]) - wy) <= (hy - margin)
  on_pad_z = abs(float(pos[2]) - expected_z) <= 0.015
  return in_x and in_y and on_pad_z
