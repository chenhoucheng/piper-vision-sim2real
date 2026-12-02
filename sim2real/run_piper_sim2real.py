#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PiPER 同构 Sim-to-Real 分阶段抓取放置脚本（支持 --mode sim 与 --mode real）。

分阶段安全验收流程（强推严格按 0 -> 1 -> 2 -> 3 推进）：
  Stage 0（只读体检，机械臂不动）：检查连接、关节编码器、相机画面、OpenCV 识别与 IK 可达性；
  Stage 1（限速干跑，悬停不下降不闭爪）：扫描 -> 悬停物体上方 11cm -> 悬停白色区域上方 11cm -> 安全归零；
  Stage 2（单物体低速抓放）：默认抓 red_cube（可 --target 指定），含夹持反馈双重校验与垂直撤离；
  Stage 3（全 3 物体低速抓放）：依次抓红方块、黄圆柱、绿球放入白色区域并静止验收。
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
  sys.path.insert(0, THIS_DIR)

import device_layer as dev_mod
import vision_multi


def _parse_xy(text: Optional[str]) -> Optional[tuple[float, float]]:
  if not text:
    return None
  parts = [float(p.strip()) for p in text.split(',')]
  if len(parts) != 2:
    raise ValueError('坐标格式应为 x,y（单位米），例如 0.20,-0.22')
  return parts[0], parts[1]


def _confirm_real_motion(stage: int, peak_dps: float) -> None:
  print('\n' + '=' * 62)
  print(f'[真机安全确认] 即将执行 Stage {stage}，单关节峰值限速 = {peak_dps:.1f}°/s')
  print('请确认：1) 工作区已清空  2) 急停/电源开关触手可及  3) 有人现场值守')
  print('=' * 62)
  ans = input('输入 YES 并回车以继续（其余输入立即退出）: ').strip()
  if ans != 'YES':
    print('已取消真机运动。')
    sys.exit(0)


def _plan_pick_waypoints(
    device: dev_mod.PiperDevice,
    obj_name: str,
    obj_xy: tuple[float, float],
    place_xy: tuple[float, float],
    q_seed_deg: np.ndarray,
) -> tuple[Optional[dict[str, np.ndarray]], str]:
  """运动前一次性做完全部关键点 IK 可达性与限位预检，避免走到一半被固件钳位。"""
  half_h = vision_multi.OBJECT_META[obj_name]['half_height']
  if device.mode == 'real':
    # 真机沿用 pick_duck_real.py 实测验证的夹持中心高度：抓点 52mm（指尖离桌 6mm），悬停 102mm
    grasp_z = device.table_z_m + 0.052
    hover_z = device.table_z_m + 0.102
    place_z = device.table_z_m + 0.056
  else:
    hover_z = device.table_z_m + 0.090
    grasp_z = max(device.table_z_m + half_h + 0.002, device.table_z_m + 0.021)
    place_z = max(grasp_z + 0.006, device.table_z_m + half_h + 0.008)

  q_pre, msg = device.solve_top_down_ik_deg(obj_xy, hover_z, q_seed_deg)
  if q_pre is None:
    return None, f'PRE_GRASP 不可达: {msg}'

  q_down, msg = device.solve_top_down_ik_deg(obj_xy, grasp_z, q_pre)
  if q_down is None:
    return None, f'DESCEND 不可达: {msg}'

  q_transit, msg = device.solve_top_down_ik_deg(place_xy, hover_z, q_pre)
  if q_transit is None:
    return None, f'TRANSIT(白色区域上方) 不可达: {msg}'

  q_place, msg = device.solve_top_down_ik_deg(place_xy, place_z, q_transit)
  if q_place is None:
    return None, f'DESCEND_PLACE 不可达: {msg}'

  return {
      'pre_grasp': q_pre,
      'descend': q_down,
      'lift': q_pre,
      'transit': q_transit,
      'descend_place': q_place,
      'retreat': q_transit,
  }, 'OK'


def execute_one_object(
    device: dev_mod.PiperDevice,
    obj_name: str,
    obj_xy: tuple[float, float],
    place_xy: tuple[float, float],
    peak_dps: float,
    dry_run: bool = False,
) -> bool:
  """对单个物体执行安全预检 + 完整抓取放置（或 dry_run 悬停干跑）。"""
  print(
      f'\n--- [{obj_name}] 视觉坐标=({obj_xy[0]:.3f},{obj_xy[1]:.3f})m '
      f'-> 目标=({place_xy[0]:.3f},{place_xy[1]:.3f})m ---'
  )
  q_seed = device.get_joints_deg()
  wps, msg = _plan_pick_waypoints(device, obj_name, obj_xy, place_xy, q_seed)
  if wps is None:
    print(f'  [预检拦截] 跳过 {obj_name}：{msg}')
    return False

  print('  [1/6] 张开夹爪并移动到物体上方悬停 (PRE_GRASP)...')
  device.set_gripper_mm(70.0, wait_s=0.4)
  device.move_joints_deg(wps['pre_grasp'], duration_s=1.8, peak_dps=peak_dps)

  if dry_run:
    print('  [干跑模式] 已安全悬停在物体正上方，跳过下降抓取，直飞白色区域上方验证...')
    device.move_joints_deg(wps['transit'], duration_s=2.0, peak_dps=peak_dps)
    print('  [干跑通过] 物体上方与白色区域上方均平滑可达！')
    return True

  print('  [2/6] 垂直下探到抓取高度 (DESCEND)...')
  device.move_joints_deg(wps['descend'], duration_s=1.4, peak_dps=min(peak_dps, 20.0))

  print('  [3/6] 平稳闭合夹爪并做第 1 次夹持校验 (CLOSE)...')
  grip_mm = device.set_gripper_mm(0.0, effort=1200, wait_s=0.75)
  print(f'        合爪后实测开口: {grip_mm:.1f} mm')
  if grip_mm < 12.0:
    print('  [校验失败] 夹爪几乎完全合拢（疑似空抓），立即垂直撤离中止本物体！')
    device.set_gripper_mm(70.0, wait_s=0.4)
    device.move_joints_deg(wps['lift'], duration_s=1.4, peak_dps=peak_dps)
    return False

  print('  [4/6] 垂直抬起并做第 2 次防滑脱校验 (LIFT)...')
  device.move_joints_deg(wps['lift'], duration_s=1.5, peak_dps=peak_dps)
  grip_after_lift = device.get_gripper_mm()
  print(f'        抬起后实测开口: {grip_after_lift:.1f} mm')
  if grip_after_lift < 12.0:
    print('  [校验失败] 抬升过程中物体滑脱，中止搬运！')
    device.set_gripper_mm(70.0, wait_s=0.4)
    return False

  print('  [5/6] 安全高度平移至白色区域并轻放 (TRANSIT -> PLACE -> RELEASE)...')
  device.move_joints_deg(wps['transit'], duration_s=2.0, peak_dps=peak_dps)
  device.move_joints_deg(
      wps['descend_place'], duration_s=1.4, peak_dps=min(peak_dps, 20.0)
  )
  device.set_gripper_mm(70.0, wait_s=0.5)

  print('  [6/6] 先垂直撤离离开物体 (RETREAT)...')
  device.move_joints_deg(wps['retreat'], duration_s=1.4, peak_dps=peak_dps)
  return True


def main() -> None:
  parser = argparse.ArgumentParser(
      description='PiPER Sim-to-Real 同构视觉抓取放置脚本'
  )
  parser.add_argument('--mode', choices=('sim', 'real'), default='sim')
  parser.add_argument('--stage', type=int, choices=(0, 1, 2, 3), default=3)
  parser.add_argument(
      '--target',
      choices=('red_cube', 'yellow_cylinder', 'green_sphere', 'yellow_duck', 'all'),
      default='all',
  )
  parser.add_argument(
      '--zone-color',
      choices=('white', 'black'),
      default='white',
      help='目标放置区颜色：仿真默认 white，白桌黑垫真机用 black',
  )
  parser.add_argument('--can', default='can0', help='真机 CAN 接口名')
  parser.add_argument(
      '--calib',
      default=dev_mod.DEFAULT_REAL_CALIB_PATH,
      help='真机手眼标定 npz 路径（默认使用最新高精度 duck_visual_calibration.npz）',
  )
  parser.add_argument(
      '--piper-rl-dir',
      default='',
      help='包含 piper_arm.py / real_vision.py 的目录路径',
  )
  parser.add_argument(
      '--speed-dps',
      type=float,
      default=dev_mod.DEFAULT_REAL_PEAK_DPS,
      help='单关节峰值限速（度/秒，默认 25°/s，硬上限 55°/s）',
  )
  parser.add_argument(
      '--white-zone-xy',
      default='',
      help='可选：手工指定白色区域中心 x,y（米），当现场桌面反光干扰白色识别时兜底',
  )
  parser.add_argument('--randomize', action='store_true', help='仅 sim：随机摆放物体')
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--yes', action='store_true', help='跳过真机交互确认（慎用）')
  args = parser.parse_args()

  peak_dps = min(float(args.speed_dps), dev_mod.MAX_REAL_PEAK_DPS)
  manual_zone = _parse_xy(args.white_zone_xy)

  if args.mode == 'real' and args.stage > 0 and not args.yes:
    _confirm_real_motion(args.stage, peak_dps)

  device: dev_mod.PiperDevice
  if args.mode == 'sim':
    device = dev_mod.SimPiperDevice(randomize=args.randomize, seed=args.seed)
  else:
    device = dev_mod.RealPiperDevice(
        can_port=args.can,
        calib_path=args.calib,
        piper_rl_dir=args.piper_rl_dir or None,
        peak_dps=peak_dps,
    )

  debug_img = os.path.join(THIS_DIR, f'scan_debug_{args.mode}_stage{args.stage}.jpg')

  try:
    device.connect(enable_motors=(args.stage > 0))
    print(f'[状态] 当前关节反馈(度): {np.round(device.get_joints_deg(), 2).tolist()}')
    try:
      print(f'[状态] 当前夹爪开口: {device.get_gripper_mm():.1f} mm')
    except Exception as exc:
      print(f'[状态] 当前夹爪反馈暂不可用: {exc}')

    # Stage 1~3 需要先移到无遮挡扫描姿态；Stage 0 只读绝不移动机械臂
    if args.stage > 0:
      if args.mode == 'real':
        print('[扫描] 移动至安全扫描姿态 REAL_SCAN_Q_DEG (j5=62°)...')
        device.move_joints_deg(
            dev_mod.REAL_SCAN_Q_DEG, duration_s=2.2, peak_dps=peak_dps
        )
      else:
        # 仿真中移至左后方避让俯视相机
        sim_clear_deg = np.degrees([1.65, 0.85, -1.35, 0.0, 0.80, 0.0])
        device.move_joints_deg(sim_clear_deg, duration_s=1.2, peak_dps=45.0)
      device.step_settle(0.3)

    # 确定待执行目标列表
    if args.stage == 2 and args.target == 'all':
      target_names = ['red_cube']
    elif args.target == 'all':
      target_names = list(vision_multi.OBJECT_ORDER)
    else:
      target_names = [args.target]

    # 多帧中位数视觉检测
    zone_xy, det_objs = vision_multi.detect_multiframe_median(
        device,
        n_frames=5,
        camera_name='scan',
        zone_color=args.zone_color,
        target_names=tuple(target_names),
        debug_out_path=debug_img,
    )
    if zone_xy is None and manual_zone is not None:
      zone_xy = manual_zone
      print(f'[视觉] 未自动检出{args.zone_color}区域，改用手工兜底坐标: {zone_xy}')

    print(f'[视觉] {args.zone_color}放置区中心: {zone_xy}')
    print(f'[视觉] 检出目标物体: {det_objs}')
    print(f'[视觉] 标注诊断图已保存至: {debug_img}')

    # Stage 0 只读体检：仅打印可达性预检结果，绝不下发运动指令
    if args.stage == 0:
      print('\n=== Stage 0 只读体检：IK 可达性与限位预检 ===')
      if zone_xy is None:
        print('  [提示] 画面中未识别到白色区域（可调整扫描姿态或传 --white-zone-xy）。')
      else:
        q_now = device.get_joints_deg()
        for name in target_names:
          if name not in det_objs:
            print(f'  [{name}] 未在相机视野中检测到')
            continue
          ox, oy = vision_multi.OBJECT_META[name]['place_offset']
          place_xy = (zone_xy[0] + ox, zone_xy[1] + oy)
          wps, msg = _plan_pick_waypoints(
              device, name, det_objs[name], place_xy, q_now
          )
          print(f'  [{name}] 预检结果: {msg}')
      print('Stage 0 只读体检结束（机械臂未发生任何运动）。')
      return

    if zone_xy is None:
      raise RuntimeError('未检测到白色放置区域，请检查画面或传入 --white-zone-xy')

    ok_count = 0
    run_count = 0
    for name in target_names:
      if name not in det_objs:
        print(f'[跳过] 视野中未检测到 {name}')
        continue
      run_count += 1
      ox, oy = vision_multi.OBJECT_META[name]['place_offset']
      place_xy = (zone_xy[0] + ox, zone_xy[1] + oy)
      success = execute_one_object(
          device,
          name,
          det_objs[name],
          place_xy,
          peak_dps=peak_dps,
          dry_run=(args.stage == 1),
      )
      if success:
        ok_count += 1

    # 回到安全折叠态并等待物体静止
    device.move_joints_deg(
        dev_mod.PICK_HOME_Q_DEG, duration_s=2.0, peak_dps=peak_dps
    )
    device.step_settle(0.6)

    # 仿真模式下打印最终物理真值验收
    if isinstance(device, dev_mod.SimPiperDevice) and args.stage >= 2:
      import scene_builder

      phys_ok = 0
      for name in target_names:
        pos = device.get_gt_object_pos(name)
        in_z = (
            scene_builder.is_object_in_white_zone(pos, name)
            if pos is not None
            else False
        )
        print(
            f'  [仿真物理验收] {name:16s}: pos={np.round(pos, 3)} ->'
            f" {'PASS' if in_z else 'FAIL'}"
        )
        if in_z:
          phys_ok += 1
      print(f'\n=== 仿真同构验收完成：{phys_ok}/{len(target_names)} 稳停白色区域 ===')
    else:
      print(f'\n=== Stage {args.stage} 执行完成：{ok_count}/{run_count} 通过 ===')

  finally:
    # 任何正常结束、异常或 Ctrl+C，均先平滑回零位核验反馈后再安全失能
    device.safe_park_and_close(disable_after_park=(args.stage > 0))


if __name__ == '__main__':
  main()
