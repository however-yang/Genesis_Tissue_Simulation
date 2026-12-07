# HYC Genesis 全链路测试记录

日期：2026-11-25，Asia/Shanghai。使用项目 `.venv` 和 `HYCtissue/native/bin/LiverCudaSim.dll`。
配置和 DLL 的实际路径、SHA256、子命令、退出码与耗时保存在各次 `report.json` 中。

## 已运行的检查

| 检查 | 本次结果 |
| --- | --- |
| Python 运动、外部 I/O、统一参数、CUDA 参数打包 | 51 项通过 |
| 真实 GPU 耦合、单一关节步进、子步计数、反馈和重置 | 3 项通过 |
| 外部 JSON → HYC CUDA → 组织 → Genesis | 3 用户帧；初始化及运行共 12 子步 |
| 最终真实反馈与显示检查 | 六段变换、共同铰点、实际夹口间隙及图像检查通过；组织表面 15,056 三角形 |
| 关闭切割许可对照 | 300 帧，903 原生子步；断裂数 0，126 帧有实际组织阻挡 |
| 开启切割许可完整序列 | 1,185 帧，3,558 原生子步；断裂数 3，最多 45 个夹持点 |
| 切割后重置、再步进及释放 | 通过 |
| 实际 CMD 启动入口 | `run_full_chain.cmd --mode full` 返回 0 |

关闭切割时，左右刃最大载荷为 3.973 / 4.511 N；开启切割时为 31.760 / 11.930 N。
这些是本次测量结果；现有验证检查组织受载、阻挡、切割许可与断裂，不作为动力学参数的实验标定。

## 结果位置

- [短全链路报告](results/verification-20261125/report.json)
- [完整测试报告](results/full-verification-20261125/report.json)
- [实际 Genesis 图像](results/full-verification-20261125/coupled/scene.png)
- [接触及切割指标](results/full-verification-20261125/contact/results.json)
- [完整接触日志](results/full-verification-20261125/contact_cutting.log)

本次离屏图像检查对应短运行的最终真实状态。完整接触验证由同一集成 DLL 执行，组织断裂后表面检查通过。
需要观察整个过程时运行 `run_window.cmd --demo`；本次没有自动操作交互窗口。

Roll/Pitch/Yaw 仍为指定运动学；组织反馈能修正实际平移和开合，独立关节力矩动力学未纳入本次验收。

## 先旋转夹爪，再夹持和切割

`run_rotate_then_cut.cmd --headless` 已在实际 GPU 和 Genesis 上运行并通过，采用 `wall-traction` 预设。

- 旋转阶段 270 帧：含移到组织上方，Roll 45°→0°、Pitch 30°→0°、Yaw 30°→0°；实际 GPU 角度到位。
- 旋转后重建初始组织状态，再进行 1,440 帧夹持、牵拉、三轮剪切和退刀。
- 产生 3 次真实断裂，最多 54 个夹持点；左右刃最大载荷为 2.112 / 1.967 N。
- 最终组织表面 15,300 个三角形。旋转近景、各阶段图像和切割后的图像已查看。

结果见 [旋转与切割摘要](results/rotation-cut-verification-20261125/summary.json)、
[Pitch 旋转近景](results/rotation-cut-verification-20261125/rotation_03.png) 和
[切割后组织](results/rotation-cut-verification-20261125/cutting_final.png)。

## 加大夹持后的关节旋转，再剪切

日期：2026-11-26。命令：`run_grasp_rotate_cut_large.cmd --headless`。新入口调用同一套 HYC CUDA/组织会话与 Genesis 渲染。

- 先夹持 345 帧，再分段旋转 240 帧，最终达到并保持 Roll 45°、Pitch 20°、Yaw 20°。
- 旋转前、旋转中最少及旋转后的夹持点均为 54；原有 84 个组织核心绑定全部保留。
- 旋转阶段的组织最大位移为 1.31183 cm（约 13.12 mm），夹爪最大总载荷 16.058 N。
- 随后执行 1,095 帧剪切及退刀，发生 2 次真实断裂。左右刃最大载荷分别为 6.392 / 6.070 N。
- 最终组织表面 15,076 个三角形。大角度旋转和剪切后的真实 Genesis 图像均已查看。

本轮沿用原剪刀路径。断裂计数为 2，原小角度测试为 3；本次通过的是持续夹持、大角度控制及真实剪切响应检查，
不是组织完全切离或动力学参数标定验收。

结果见 [大角度摘要](results/grasp-large-rotate-cut-verification-20261126/summary.json)、
[45°/20°/20° 夹持旋转](results/grasp-large-rotate-cut-verification-20261126/rotation_10.png) 和
[后续剪切](results/grasp-large-rotate-cut-verification-20261126/cutting_final.png)。

## 摄像机可视化物体

`run_camera_scene.cmd --snapshot` 已运行通过，生成第三人称观察图与实际拍摄图，两张图均已查看。
相机位置为老师的 `(0.008, -0.078, 0.048)` m，观察目标为 `(0.006, -0.006, 0.008)` m。
第三人称视角显示蓝色相机、青色视锥与金色光轴；实际拍摄画面隐藏这些标记。

实际 GPU / Genesis 集成测试通过：

```cmd
.venv\Scripts\python.exe -B -m unittest HYC_Genesis_TEST.test_camera_object -v
```

这一项集成测试检查了老师默认位姿、模型变换和视锥目标点同步、六方向移动、V 切换和 R 复位。
像素比较确认模型在第三人称画面可见，并且切换视角不会污染实际拍摄画面；移动后画面改变，复位后恢复原图。
无效位置输入不会改变相机位姿，相机按键不会增加物理帧或原生子步。
随后推进一帧，检查原生子步增量与原有 `draw_frame` 渲染接口仍正常。
本次未重复完整夹持/切割流程；相机模型尚未参与组织碰撞或动力学。

结果见 [相机第三人称图](results/camera-object-verification-20261127/camera_scene.png)、
[老师相机拍摄图](results/camera-object-verification-20261127/camera_scene_camera.png) 和
[相机状态](results/camera-object-verification-20261127/camera_state.json)。
