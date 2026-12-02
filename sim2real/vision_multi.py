#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sim-to-Real 通用视觉检测模块（支持白色区域 / 黑色垫子区域 + 红/黄/绿/小黄鸭）。"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

# 待抓目标元数据（高度、放置区相对偏移、绘制颜色）
OBJECT_META = {
    'red_cube': {
        'half_height': 0.020,
        'place_offset': (-0.044, 0.036),
        'bgr': (0, 60, 255),
    },
    'yellow_cylinder': {
        'half_height': 0.025,
        'place_offset': (0.044, 0.036),
        'bgr': (0, 220, 255),
    },
    'green_sphere': {
        'half_height': 0.021,
        'place_offset': (0.000, -0.040),
        'bgr': (40, 220, 60),
    },
    'yellow_duck': {
        # 真机小黄鸭（沿用 pick_duck_real.py 已验证的 51mm 夹持高度，放于放置区正中）
        'half_height': 0.026,
        'place_offset': (0.0, 0.0),
        'bgr': (0, 230, 255),
    },
}
OBJECT_ORDER = ('red_cube', 'yellow_cylinder', 'green_sphere')


def _hsv_mask_for_object(hsv: np.ndarray, obj_name: str) -> np.ndarray:
  if obj_name == 'red_cube':
    return cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 100, 70]), np.array([12, 255, 255])),
        cv2.inRange(hsv, np.array([168, 100, 70]), np.array([180, 255, 255])),
    )
  if obj_name in ('yellow_cylinder', 'yellow_duck'):
    # 兼容实验室冷色光下小黄鸭实测范围 (H15-40, S70-255, V80-255)
    return cv2.inRange(hsv, np.array([15, 70, 80]), np.array([40, 255, 255]))
  if obj_name == 'green_sphere':
    return cv2.inRange(hsv, np.array([42, 80, 60]), np.array([86, 255, 255]))
  return np.zeros(hsv.shape[:2], dtype=np.uint8)


def pixel_to_base_xy(
    u: float, v: float, z_plane_m: float, cam_ctx: dict
) -> Optional[tuple[float, float]]:
  """将去畸变像素 (u, v) 反投影到基座坐标系水平面 z = z_plane_m。"""
  kind = cam_ctx.get('kind')
  if kind == 'mujoco':
    model = cam_ctx['model']
    data = cam_ctx['data']
    cam_id = int(cam_ctx['cam_id'])
    w, h = int(cam_ctx['width']), int(cam_ctx['height'])
    fovy_rad = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = 0.5 * h / np.tan(0.5 * fovy_rad)
    fx = fy
    ray_cam = np.array([(u - 0.5 * w) / fx, -(v - 0.5 * h) / fy, -1.0])
    cam_pos = data.cam_xpos[cam_id]
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)
    ray_w = cam_rot @ ray_cam
    if abs(float(ray_w[2])) < 1e-6:
      return None
    t = (z_plane_m - float(cam_pos[2])) / float(ray_w[2])
    hit = cam_pos + t * ray_w
    return float(hit[0]), float(hit[1])

  if kind == 'real_handeye':
    K = cam_ctx.get('K')
    R_c2g = cam_ctx.get('R_cam2gripper')
    t_c2g = cam_ctx.get('t_cam2gripper')
    R_g2b = cam_ctx.get('R_flange2base')
    t_g2b = cam_ctx.get('t_flange2base')
    if (
        K is not None
        and R_c2g is not None
        and t_c2g is not None
        and R_g2b is not None
        and t_g2b is not None
    ):
      K = np.asarray(K, dtype=np.float64).reshape(3, 3)
      R_c2b = np.asarray(R_g2b, dtype=np.float64) @ np.asarray(
          R_c2g, dtype=np.float64
      )
      t_c2b = np.asarray(t_g2b, dtype=np.float64).reshape(3) + (
          np.asarray(R_g2b, dtype=np.float64)
          @ np.asarray(t_c2g, dtype=np.float64).reshape(3)
      )
      ray_cam = np.linalg.solve(K, np.array([u, v, 1.0], dtype=np.float64))
      ray_base = R_c2b @ ray_cam
      if abs(float(ray_base[2])) < 1e-6:
        return None
      t = (z_plane_m - float(t_c2b[2])) / float(ray_base[2])
      if t <= 0.0:
        return None
      hit = t_c2b + t * ray_base
      return float(hit[0]), float(hit[1])

    H = cam_ctx.get('H_px2world')
    if H is not None:
      xy = cv2.perspectiveTransform(
          np.array([[[u, v]]], dtype=np.float64), np.asarray(H, dtype=np.float64)
      ).reshape(2)
      return float(xy[0]), float(xy[1])
  return None


def _detect_zone(
    hsv: np.ndarray,
    vis: np.ndarray,
    cam_ctx: dict,
    table_z_m: float,
    zone_color: str,
) -> Optional[tuple[float, float]]:
  """检测白色或黑色放置区域中心；黑色垫子模式自动排除上方背景与底部夹爪遮挡。"""
  h_img, w_img = hsv.shape[:2]
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

  if zone_color == 'black':
    # 白桌面上的深色垫子：冷色室内光下 S 可能到 140+，直接按低亮度 V<=115 分割（对比白桌 V≈230）
    mask = cv2.inRange(
        hsv,
        np.array([0, 0, 0], dtype=np.uint8),
        np.array([180, 255, 115], dtype=np.uint8),
    )
    # 屏蔽顶部背景墙/插线板区（上方 38%）与底部夹爪指尖遮挡区（下方 28%）
    mask[: int(h_img * 0.38), :] = 0
    mask[int(h_img * 0.72) :, :] = 0
    # 排除黄色小鸭区域
    yellow = _hsv_mask_for_object(hsv, 'yellow_duck')
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(yellow))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
      return None
    best = max(contours, key=cv2.contourArea)
    if cv2.contourArea(best) < 2500.0:
      return None
    # 用距离变换挑选黑垫内部安全腹地，同时禁止落点漂到图像边缘并限制在真机舒适可达半径内 (r<=365mm)
    cm = np.zeros_like(mask)
    cv2.drawContours(cm, [best], -1, 255, -1)
    cm[0, :] = cm[-1, :] = cm[:, 0] = cm[:, -1] = 0
    dt = cv2.distanceTransform(cm, cv2.DIST_L2, 5)

    # 在内部候选点（距边缘 >= 20px）中稀疏采样，优先选择 r <= 0.365m 且居中的安全落点
    best_pt = None
    best_score = -1e9
    step = 10
    for py in range(step, h_img - step, step):
      for px in range(step, w_img - step, step):
        d_px = float(dt[py, px])
        if d_px < 20.0:
          continue
        cand_xy = pixel_to_base_xy(
            float(px), float(py), table_z_m + 0.002, cam_ctx
        )
        if cand_xy is None:
          continue
        r = float(np.hypot(cand_xy[0], cand_xy[1]))
        if not (0.18 <= r <= 0.365):
          continue
        # 综合内部边距（越大越稳）与离舒适半径 0.33m 的接近程度
        score = d_px - 120.0 * abs(r - 0.33)
        if score > best_score:
          best_score = score
          best_pt = (float(px), float(py), cand_xy)

    if best_pt is None:
      _, _, _, max_loc = cv2.minMaxLoc(dt)
      u, v = float(max_loc[0]), float(max_loc[1])
      xy = pixel_to_base_xy(u, v, table_z_m + 0.002, cam_ctx)
      if xy is None or not (0.14 <= np.hypot(xy[0], xy[1]) <= 0.42):
        return None
    else:
      u, v, xy = best_pt
    cv2.drawContours(vis, [best], -1, (255, 160, 0), 2)
    cv2.circle(vis, (int(u), int(v)), 6, (255, 160, 0), -1)
    cv2.putText(
        vis,
        f'black_zone ({xy[0]*1000:.0f},{xy[1]*1000:.0f})mm',
        (max(5, int(u) - 95), max(22, int(v) - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 180, 0),
        2,
        cv2.LINE_AA,
    )
    return xy

  # 默认：白色区域（用于仿真深色地面上的白色垫子）
  white_mask = cv2.inRange(
      hsv,
      np.array([0, 0, 210], dtype=np.uint8),
      np.array([180, 40, 255], dtype=np.uint8),
  )
  white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)
  white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
  contours, _ = cv2.findContours(
      white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  if not contours:
    return None
  best = max(contours, key=cv2.contourArea)
  if cv2.contourArea(best) < 1200.0:
    return None
  m = cv2.moments(best)
  if m['m00'] <= 1e-6:
    return None
  u, v = m['m10'] / m['m00'], m['m01'] / m['m00']
  xy = pixel_to_base_xy(u, v, table_z_m + 0.004, cam_ctx)
  if xy is None or not (0.14 <= np.hypot(xy[0], xy[1]) <= 0.45):
    return None
  cv2.drawContours(vis, [best], -1, (255, 160, 0), 2)
  cv2.circle(vis, (int(u), int(v)), 5, (255, 160, 0), -1)
  cv2.putText(
      vis,
      f'white ({xy[0]:.3f},{xy[1]:.3f})',
      (max(5, int(u) - 70), max(18, int(v) - 10)),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.48,
      (255, 120, 0),
      1,
      cv2.LINE_AA,
  )
  return xy


def detect_white_zone_and_objects(
    bgr: np.ndarray,
    cam_ctx: dict,
    table_z_m: float = 0.0,
    zone_color: str = 'white',
    target_names: Optional[tuple[str, ...]] = None,
    debug_out_path: Optional[str] = None,
) -> tuple[Optional[tuple[float, float]], dict[str, tuple[float, float]]]:
  """从单帧 BGR 图像检测目标放置区与待抓物体的基座坐标 (x, y)。"""
  hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
  vis = bgr.copy()
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

  zone_xy = _detect_zone(hsv, vis, cam_ctx, table_z_m, zone_color)

  names = target_names if target_names is not None else OBJECT_ORDER
  objects: dict[str, tuple[float, float]] = {}
  h_img, w_img = hsv.shape[:2]

  for name in names:
    mask = _hsv_mask_for_object(hsv, name)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    # 小黄鸭投影到桌面平面（与 pick_duck_real.py 一致）；规则几何体投影到 1.5*half_h
    z_proj = (
        table_z_m
        if name == 'yellow_duck'
        else table_z_m + OBJECT_META[name]['half_height'] * 1.5
    )
    for cnt in cnts:
      if cv2.contourArea(cnt) < 70.0:
        break
      x, y, bw, bh = cv2.boundingRect(cnt)
      if x < 6 or y < 6 or x + bw > w_img - 6 or y + bh > h_img - 6:
        continue
      if name == 'yellow_duck':
        cm = np.zeros_like(mask)
        cv2.drawContours(cm, [cnt], -1, 255, -1)
        dt = cv2.distanceTransform(cm, cv2.DIST_L2, 5)
        _, _, _, max_loc = cv2.minMaxLoc(dt)
        u, v = float(max_loc[0]), float(max_loc[1])
      else:
        m = cv2.moments(cnt)
        if m['m00'] <= 1e-6:
          continue
        u, v = m['m10'] / m['m00'], m['m01'] / m['m00']
      xy = pixel_to_base_xy(u, v, z_proj, cam_ctx)
      if xy is None:
        continue
      r = float(np.hypot(xy[0], xy[1]))
      if not (0.14 <= r <= 0.48):
        continue
      objects[name] = xy
      col = OBJECT_META[name]['bgr']
      cv2.drawContours(vis, [cnt], -1, col, 2)
      cv2.circle(vis, (int(u), int(v)), 5, (0, 0, 255), -1)
      cv2.putText(
          vis,
          f'{name} ({xy[0]*1000:.0f},{xy[1]*1000:.0f})mm',
          (max(5, int(u) - 80), max(22, int(v) - 10)),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.48,
          col,
          2,
          cv2.LINE_AA,
      )
      break

  if debug_out_path:
    ok, buf = cv2.imencode('.jpg', vis)
    if ok:
      buf.tofile(debug_out_path)

  return zone_xy, objects


def detect_multiframe_median(
    device,
    n_frames: int = 5,
    camera_name: str = 'scan',
    zone_color: str = 'white',
    target_names: Optional[tuple[str, ...]] = None,
    debug_out_path: Optional[str] = None,
) -> tuple[Optional[tuple[float, float]], dict[str, tuple[float, float]]]:
  """连续采集多帧取中位数坐标，显著抑制真机压缩与反光抖动。"""
  names = target_names if target_names is not None else OBJECT_ORDER
  zone_samples: list[tuple[float, float]] = []
  obj_samples: dict[str, list[tuple[float, float]]] = {k: [] for k in names}
  for i in range(max(1, n_frames)):
    bgr, ctx = device.capture_bgr(camera_name=camera_name)
    out_p = debug_out_path if i == n_frames - 1 else None
    z_xy, objs = detect_white_zone_and_objects(
        bgr,
        ctx,
        table_z_m=device.table_z_m,
        zone_color=zone_color,
        target_names=names,
        debug_out_path=out_p,
    )
    if z_xy is not None:
      zone_samples.append(z_xy)
    for name, xy in objs.items():
      obj_samples[name].append(xy)

  zone_med: Optional[tuple[float, float]] = None
  if zone_samples:
    arr = np.asarray(zone_samples, dtype=np.float64)
    zone_med = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))

  objs_med: dict[str, tuple[float, float]] = {}
  for name, pts in obj_samples.items():
    if pts:
      arr = np.asarray(pts, dtype=np.float64)
      objs_med[name] = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))

  return zone_med, objs_med
