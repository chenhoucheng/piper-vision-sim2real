"""基于 OpenCV 俯视相机 + 腕部相机的实时视觉定位与眼在手上视觉伺服模块。

全程不读取仿真物体/白色区域的真值坐标：
1. overhead 俯视相机：空爪避让后一次性检测白色放置区与全部待抓物体的粗略世界坐标；
2. wrist_down 腕部相机：机械臂悬停在目标上方后，通过眼在手上射线投影精修 XY 偏置，
   可将俯视标定/粗定位误差（即便达 ±15 mm）收敛至毫米级。
"""

from __future__ import annotations

import cv2
import mujoco
import numpy as np
import scene_builder


def pixel_to_world_on_plane(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    u: float,
    v: float,
    width: int,
    height: int,
    z_plane: float,
) -> tuple[float, float]:
  """将相机像素坐标 (u, v) 按针孔模型反投影到世界水平面 z = z_plane。"""
  fovy_rad = np.deg2rad(float(model.cam_fovy[cam_id]))
  fy = 0.5 * height / np.tan(0.5 * fovy_rad)
  fx = fy
  cx = 0.5 * width
  cy = 0.5 * height

  # MuJoCo 相机坐标系：+X 右，+Y 上，-Z 为视线前方
  x_cam = (u - cx) / fx
  y_cam = -(v - cy) / fy
  ray_cam = np.array([x_cam, y_cam, -1.0], dtype=np.float64)

  cam_pos = data.cam_xpos[cam_id]
  cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
  ray_world = cam_rot @ ray_cam

  denom = float(ray_world[2])
  if abs(denom) < 1e-6:
    return float(cam_pos[0]), float(cam_pos[1])
  t = (z_plane - float(cam_pos[2])) / denom
  hit = cam_pos + t * ray_world
  return float(hit[0]), float(hit[1])


def _object_hsv_mask(hsv: np.ndarray, obj_name: str) -> np.ndarray:
  """返回指定颜色物体的 HSV 二值掩膜。"""
  if obj_name == 'red_cube':
    return cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 110, 75]), np.array([12, 255, 255])),
        cv2.inRange(hsv, np.array([168, 110, 75]), np.array([180, 255, 255])),
    )
  if obj_name == 'yellow_cylinder':
    return cv2.inRange(
        hsv, np.array([18, 115, 95]), np.array([38, 255, 255])
    )
  if obj_name == 'green_sphere':
    return cv2.inRange(
        hsv, np.array([45, 85, 65]), np.array([85, 255, 255])
    )
  return np.zeros(hsv.shape[:2], dtype=np.uint8)


def _draw_color_bgr(obj_name: str) -> tuple[int, int, int]:
  return {
      'red_cube': (0, 60, 255),
      'yellow_cylinder': (0, 220, 255),
      'green_sphere': (40, 220, 60),
  }.get(obj_name, (255, 255, 0))


def _largest_contour_centroid(
    mask: np.ndarray, min_area: float = 80.0
) -> tuple[tuple[float, float], np.ndarray] | None:
  """提取二值掩膜中面积最大的连通域质心与轮廓。"""
  kernel = np.ones((3, 3), np.uint8)
  clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
  clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
  contours, _ = cv2.findContours(
      clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  if not contours:
    return None
  largest = max(contours, key=cv2.contourArea)
  if cv2.contourArea(largest) < min_area:
    return None
  moments = cv2.moments(largest)
  if moments['m00'] <= 1e-6:
    return None
  u = moments['m10'] / moments['m00']
  v = moments['m01'] / moments['m00']
  return (float(u), float(v)), largest


def detect_scene_from_overhead_rgb(
    rgb: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_name: str = 'overhead',
    debug_out_path: str | None = None,
    return_annotated: bool = False,
):
  """从俯视 RGB 图像中检测白色放置区中心以及三种待抓物体的世界坐标。"""
  cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
  height, width = rgb.shape[:2]
  hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
  debug_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

  # 1. 检测白色放置区域（高亮度、低饱和度）
  white_mask = cv2.inRange(
      hsv,
      np.array([0, 0, 215], dtype=np.uint8),
      np.array([180, 35, 255], dtype=np.uint8),
  )
  zone_center: tuple[float, float] | None = None
  white_res = _largest_contour_centroid(white_mask, min_area=1200.0)
  if white_res is not None:
    (wu, wv), w_cnt = white_res
    zone_center = pixel_to_world_on_plane(
        model, data, cam_id, wu, wv, width, height, scene_builder.WHITE_ZONE_TOP_Z
    )
    cv2.drawContours(debug_bgr, [w_cnt], -1, (255, 160, 0), 2)
    cv2.circle(debug_bgr, (int(wu), int(wv)), 5, (255, 160, 0), -1)
    cv2.putText(
        debug_bgr,
        f'white ({zone_center[0]:.3f},{zone_center[1]:.3f})',
        (max(5, int(wu) - 70), max(18, int(wv) - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 120, 0),
        1,
        cv2.LINE_AA,
    )

  # 2. 检测三种彩色抓取物（过滤底座附近区域防误检）
  detected_objects: dict[str, tuple[float, float]] = {}
  for name in scene_builder.OBJECT_ORDER:
    mask = _object_hsv_mask(hsv, name)
    kernel = np.ones((3, 3), np.uint8)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    z_proj = scene_builder.OBJECT_SPECS[name]['half_height'] * 1.5
    for cnt in contours:
      if cv2.contourArea(cnt) < 60.0:
        break
      m = cv2.moments(cnt)
      if m['m00'] <= 1e-6:
        continue
      u = m['m10'] / m['m00']
      v = m['m01'] / m['m00']
      wx, wy = pixel_to_world_on_plane(
          model, data, cam_id, u, v, width, height, z_proj
      )
      if np.hypot(wx, wy) < 0.17:
        continue
      detected_objects[name] = (wx, wy)
      col = _draw_color_bgr(name)
      cv2.drawContours(debug_bgr, [cnt], -1, col, 2)
      cv2.circle(debug_bgr, (int(u), int(v)), 4, col, -1)
      cv2.putText(
          debug_bgr,
          f'{name} ({wx:.3f},{wy:.3f})',
          (max(5, int(u) - 65), max(18, int(v) - 8)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.42,
          col,
          1,
          cv2.LINE_AA,
      )
      break

  if debug_out_path:
    ok, buf = cv2.imencode('.jpg', debug_bgr)
    if ok:
      buf.tofile(debug_out_path)

  if return_annotated:
    annotated_rgb = cv2.cvtColor(debug_bgr, cv2.COLOR_BGR2RGB)
    return zone_center, detected_objects, annotated_rgb
  return zone_center, detected_objects


def detect_object_from_wrist_rgb(
    rgb: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    obj_name: str,
    cam_name: str = 'wrist_down',
    debug_out_path: str | None = None,
) -> tuple[tuple[float, float] | None, np.ndarray]:
  """眼在手上视觉伺服：用 wrist_down 腕部相机精定位当前悬停下方的目标物体。"""
  cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
  height, width = rgb.shape[:2]
  hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
  debug_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

  mask = _object_hsv_mask(hsv, obj_name)
  # 遮掉画面最边缘 4% 的边界区域，避免远处干扰
  margin_y = max(2, int(height * 0.04))
  margin_x = max(2, int(width * 0.04))
  mask[:margin_y, :] = 0
  mask[-margin_y:, :] = 0
  mask[:, :margin_x] = 0
  mask[:, -margin_x:] = 0

  res = _largest_contour_centroid(mask, min_area=120.0)
  refined_xy: tuple[float, float] | None = None
  col = _draw_color_bgr(obj_name)

  # 画出图像中心十字准星
  cx, cy = width // 2, height // 2
  cv2.drawMarker(
      debug_bgr, (cx, cy), (220, 220, 220), cv2.MARKER_CROSS, 14, 1
  )

  if res is not None and cam_id >= 0:
    (u, v), cnt = res
    z_proj = scene_builder.OBJECT_SPECS[obj_name]['half_height'] * 1.5
    refined_xy = pixel_to_world_on_plane(
        model, data, cam_id, u, v, width, height, z_proj
    )
    cv2.drawContours(debug_bgr, [cnt], -1, col, 2)
    cv2.circle(debug_bgr, (int(u), int(v)), 5, col, -1)
    cv2.line(debug_bgr, (cx, cy), (int(u), int(v)), (0, 255, 255), 2)
    cv2.putText(
        debug_bgr,
        f'WRIST {obj_name}: ({refined_xy[0]:.3f},{refined_xy[1]:.3f})',
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )

  if debug_out_path:
    ok, buf = cv2.imencode('.jpg', debug_bgr)
    if ok:
      buf.tofile(debug_out_path)

  annotated_rgb = cv2.cvtColor(debug_bgr, cv2.COLOR_BGR2RGB)
  return refined_xy, annotated_rgb
