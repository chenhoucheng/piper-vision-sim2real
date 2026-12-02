"""路线 A 完整端到端压测：俯视相机粗定位 + 人工注入标定误差 + 腕部相机视觉伺服精对准。

验证目标：
1. 机械臂从 Home 姿态出发，先自动避让镜头（VIEW_CLEAR）再做 overhead 俯视相机检测；
2. 在随机扰动轮次中刻意给俯视粗定位注入 ±12 mm 的模拟外参误差，验证 wrist_down 腕部相机
   能否在悬停阶段自动把误差收敛到毫米级，并 100% 稳健抓起放进白色区域；
3. 保存第 0 轮的俯视识别图、腕部视觉伺服图和最终静止验收图。
"""

from __future__ import annotations

import os

import cv2
import ik_pick_place
import mujoco
import numpy as np
import scene_builder
import vision_perception

OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'verification_outputs'
)


def _save_rgb(rgb: np.ndarray, path: str) -> None:
  ok, buf = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
  if ok:
    buf.tofile(path)


def _set_arm_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_arm: np.ndarray,
    gripper: float,
) -> None:
  for name, val in zip(ik_pick_place.ARM_JOINT_NAMES, q_arm):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    data.qpos[model.jnt_qposadr[jid]] = float(val)
  j7 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'joint7')
  j8 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'joint8')
  data.qpos[model.jnt_qposadr[j7]] = gripper
  data.qpos[model.jnt_qposadr[j8]] = -gripper
  for name, val in zip(ik_pick_place.ACTUATOR_NAMES, (*q_arm, gripper)):
    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
    data.ctrl[aid] = float(val)
  mujoco.mj_forward(model, data)


def run_single_trial(
    trial_idx: int,
    randomize: bool,
    inject_overhead_bias_mm: float = 0.0,
    save_images: bool = False,
) -> dict:
  rng = np.random.default_rng(200 + trial_idx)
  if randomize:
    obj_pos, obj_yaw = scene_builder.sample_random_object_poses(rng)
    fric_scale = float(rng.uniform(0.85, 1.15))
    mass_scale = float(rng.uniform(0.85, 1.15))
  else:
    obj_pos, obj_yaw = None, None
    fric_scale, mass_scale = 1.0, 1.0

  spec = scene_builder.build_piper_pick_place_spec(
      show_props=True,
      object_positions=obj_pos,
      object_yaws=obj_yaw,
      friction_scale=fric_scale,
      mass_scale=mass_scale,
  )
  model = spec.compile()
  data = mujoco.MjData(model)

  # 模拟用户在 Studio 里的真实初始状态：从 Home 姿态出发
  _set_arm_pose(
      model, data, ik_pick_place.HOME_JOINTS, ik_pick_place.GRIPPER_OPEN
  )
  for _ in range(150):
    mujoco.mj_step(model, data)

  renderer = mujoco.Renderer(model, height=480, width=640)
  cam_opt = mujoco.MjvOption()
  cam_opt.sitegroup[:] = 0
  coarse_errs_mm: dict[str, float] = {}
  refined_errs_mm: dict[str, float] = {}

  try:
    if save_images:
      os.makedirs(OUT_DIR, exist_ok=True)

    def overhead_scan(d: mujoco.MjData) -> list[ik_pick_place.PickTask]:
      renderer.update_scene(d, camera='overhead', scene_option=cam_opt)
      rgb = renderer.render()
      out_p = (
          os.path.join(OUT_DIR, f'planA_trial{trial_idx}_overhead.jpg')
          if save_images
          else None
      )
      zone_xy, det_objs = vision_perception.detect_scene_from_overhead_rgb(
          rgb, model, d, cam_name='overhead', debug_out_path=out_p
      )
      if zone_xy is None:
        return []

      tasks: list[ik_pick_place.PickTask] = []
      for obj_name in scene_builder.OBJECT_ORDER:
        if obj_name not in det_objs:
          continue
        est_x, est_y = det_objs[obj_name]
        # 刻意注入俯视外参误差，验证腕部相机视觉伺服的纠偏能力
        if inject_overhead_bias_mm > 0.0:
          angle = float(rng.uniform(0, 2 * np.pi))
          r_bias = (inject_overhead_bias_mm / 1000.0)
          est_x += r_bias * float(np.cos(angle))
          est_y += r_bias * float(np.sin(angle))

        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
        gt = d.xpos[bid]
        coarse_errs_mm[obj_name] = float(
            np.hypot(est_x - gt[0], est_y - gt[1]) * 1000.0
        )
        cfg = scene_builder.OBJECT_SPECS[obj_name]
        ox, oy = cfg['place_offset']
        tasks.append(
            ik_pick_place.PickTask(
                obj_name=obj_name,
                obj_xy=(est_x, est_y),
                obj_half_height=cfg['half_height'],
                place_xy=(zone_xy[0] + ox, zone_xy[1] + oy),
                zone_center=zone_xy,
            )
        )
      return tasks

    def wrist_servo(
        d: mujoco.MjData, obj_name: str
    ) -> tuple[float, float] | None:
      renderer.update_scene(d, camera='wrist_down', scene_option=cam_opt)
      rgb = renderer.render()
      out_p = (
          os.path.join(OUT_DIR, f'planA_trial{trial_idx}_wrist_{obj_name}.jpg')
          if save_images
          else None
      )
      refined_xy, _ = vision_perception.detect_object_from_wrist_rgb(
          rgb, model, d, obj_name, cam_name='wrist_down', debug_out_path=out_p
      )
      if refined_xy is not None:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
        gt = d.xpos[bid]
        refined_errs_mm[obj_name] = float(
            np.hypot(refined_xy[0] - gt[0], refined_xy[1] - gt[1]) * 1000.0
        )
      return refined_xy

    controller = ik_pick_place.PickPlaceController(model)
    controller.start_vision_workflow(
        data, overhead_scan_fn=overhead_scan, wrist_servo_fn=wrist_servo
    )

    max_steps = int(38.0 / model.opt.timestep)
    for _ in range(max_steps):
      cmd = controller.step(data)
      if cmd is not None:
        q_cmd, g_cmd = cmd
        for name, val in zip(ik_pick_place.ACTUATOR_NAMES, (*q_cmd, g_cmd)):
          aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
          data.ctrl[aid] = float(val)
      mujoco.mj_step(model, data)
      if not controller.is_active:
        break

    if save_images:
      renderer.update_scene(data, camera='overview')
      _save_rgb(
          renderer.render(),
          os.path.join(OUT_DIR, f'planA_trial{trial_idx}_after.jpg'),
      )

    per_obj_pass: dict[str, bool] = {}
    for obj_name in scene_builder.OBJECT_ORDER:
      bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
      pos = data.xpos[bid].copy()
      vel = float(np.linalg.norm(data.cvel[bid]))
      per_obj_pass[obj_name] = bool(
          scene_builder.is_object_in_white_zone(pos, obj_name) and vel < 0.05
      )

    return {
        'trial': trial_idx,
        'bias_mm': inject_overhead_bias_mm,
        'coarse_errs_mm': coarse_errs_mm,
        'refined_errs_mm': refined_errs_mm,
        'per_obj_pass': per_obj_pass,
    }
  finally:
    renderer.close()


def main() -> None:
  print('=== 路线 A 视觉闭环 + 腕部眼在手上伺服抗误差压测 ===')
  # 第 0 轮默认位置（0 误差），第 1~4 轮随机扰动 + 刻意注入 12mm 俯视粗定位偏差
  trials = [
      run_single_trial(
          i,
          randomize=(i > 0),
          inject_overhead_bias_mm=(0.0 if i == 0 else 12.0),
          save_images=(i == 0),
      )
      for i in range(5)
  ]
  total_obj = 0
  total_pass = 0
  for r in trials:
    n_ok = sum(r['per_obj_pass'].values())
    total_obj += len(r['per_obj_pass'])
    total_pass += n_ok
    err_summary = ', '.join(
        f"{k}: {r['coarse_errs_mm'].get(k, float('nan')):.1f}mm"
        f" -> {r['refined_errs_mm'].get(k, float('nan')):.1f}mm"
        for k in scene_builder.OBJECT_ORDER
    )
    print(
        f"Trial {r['trial']} (bias={r['bias_mm']:.0f}mm) -> {n_ok}/3 |"
        f' WristIBVS({err_summary})'
    )

  print(
      f'\n汇总结果：{total_pass}/{total_obj}'
      f' ({100.0 * total_pass / max(total_obj, 1):.1f}%) 全部成功放入白色区域'
  )


if __name__ == '__main__':
  main()
