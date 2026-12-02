# PiPER 机械臂纯视觉 Sim-to-Real 抓取

基于 MuJoCo 4.0.1 和 OpenCV 的 PiPER 抓放项目。顶视 RGB 相机先做粗定位，腕部相机再用图像视觉伺服（IBVS）修正对位。仿真和真机共用任务与感知流程。

| 文件 | 用途 |
| --- | --- |
| `scene_builder.py` | 构建 PiPER、腕部相机和抓取测试场景 |
| `vision_perception.py`、`ik_pick_place.py` | 感知与逆运动学抓放状态机 |
| `sim_plugin.py`、`viewer_plugin.py` | MuJoCo Studio 仿真端和查看器端插件 |
| `run_vision_gauntlet.py` | 随机扰动与标定偏差的离线评测 |
| `sim2real/run_piper_sim2real.py` | 仿真及真机的共用入口 |
| `sim2real/device_layer.py`、`sim2real/vision_multi.py` | 设备适配与多目标视觉 |

## 仿真

安装 Python 依赖。准备兼容的 PiPER MJCF，连同它引用的网格一起放在本地，并设置 `PIPER_MODEL_XML`。模型需要保留 `link6`、关节、夹爪等本项目使用的接口名称。AgileX 的官方模型资料可参考其 [URDF 仓库](https://github.com/agilexrobotics/agx_arm_urdf)，URDF 需要转换并适配为本项目的 MJCF。实验室使用的模型网格不随此仓库分发。

```bash
python -m pip install -r requirements.txt
export PIPER_MODEL_XML=/path/to/piper.xml
python run_vision_gauntlet.py
```

Windows PowerShell 可用 `$env:PIPER_MODEL_XML = 'C:\path\to\piper.xml'`。MuJoCo Studio 的开发工作流参考了 [Google DeepMind Antigravity Robotics 插件](https://github.com/google-deepmind/robotics-antigravity-plugin)，该插件依照上游 Apache-2.0 条款单独提供。

## 真机部署

真机模式需要独立配置 PiPER 硬件适配模块 `piper_arm.py`、`real_vision.py`、CAN、RGB 相机和自己的手眼标定文件。用 `--piper-rl-dir` 指向适配器，用 `--calib` 指向标定。部署前先验证仿真，再用 `--mode real --stage 0` 检查感知与规划。运行运动阶段前请检查工作空间、限位和急停。

原创代码采用 MIT 许可证。第三方工具、模型和 SDK 保留原许可。
