# Genesis 下的 HYC 全链路测试

本目录统一调用当前实际实现：`external_io` / `MotionBridge` → `HYCtissue.CoupledSession` →
HYC CUDA 子步 → 组织接触、夹持、切割和表面重建 → `CoupledView` → Genesis 图像及轨迹。
源代码、依赖副本、测试日志和结果现已集中到 HYC。当前入口见 [HYC 总说明](../README.md)，参数仍为同一份 config.toml。

本次运行记录见 [TEST_REPORT.md](TEST_REPORT.md)：短全链路和完整接触/切割验证均通过。

## 开始测试（VS Code / CMD）

在 VS Code 中打开 `C:\Simulation_Study`，使用 CMD 终端：

```cmd
cd /d C:\Simulation_Study
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.run
```

默认执行 `smoke`：Python 接口测试、3 项真实 CUDA 耦合检查、3 用户帧联合求解、Genesis 内存渲染检查，
再检查原生子步数、实际部件变换、实际开合间隙和组织表面。它验证短全链路，不代替完整接触/切割验收。
模板 `HYC/test_scenarios/smoke.json` 的步数及 `dt_s` 按当前 `--steps` 与运行配置写入本次 `smoke_input.json`。原旋转输入也已集中到 [场景目录](/C:/Simulation_Study/HYC/test_scenarios/README.md)，旧输入路径兼容。
原生集成 DLL 必须为 `HYC/HYCtissue/native/bin/LiverCudaSim.dll`；缺少时会明确失败，不回退到旧组织 DLL。

需要编译集成 DLL 时：

```cmd
cmake -S HYC/HYCtissue/native -B HYC/HYCtissue/native/build
cmake --build HYC/HYCtissue/native/build --config Release
```

## 摄像机物体与观察视角

先打开静态场景，检查摄像机模型和拍摄方向：

```cmd
cd /d C:\Simulation_Study
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.camera_scene
```

默认显示第三人称观察视角：蓝色模型表示实际拍摄相机，青色线框表示视锥，金色线表示光轴和观察目标。
实际拍摄相机沿用老师 `wall-traction` 的设置，来源为 `HYC/teacher_dependencies/endoscopic_tissue/scenario.py` 的 wall 预设：
位置 `(0.008, -0.078, 0.048)`，观察目标 `(0.006, -0.006, 0.008)`，FOV 43°。
坐标为 Genesis 世界坐标，单位米，Z 轴向上；第三人称相机用于观察这个模型。

点击图像窗口后，使用以下按键：

| 按键 | 功能 |
| --- | --- |
| V | 切换第三人称视角与实际拍摄画面 |
| A / D | 实际相机沿世界 X 轴负向 / 正向移动 |
| W / S | 实际相机沿世界 Y 轴正向 / 负向移动 |
| [ / ] | 实际相机沿世界 Z 轴负向 / 正向移动 |
| R | 恢复老师的相机位置和观察目标 |
| F | 调整第三人称视角，容纳夹爪与相机模型 |
| Esc | 退出 |

每次平移 0.005 m（5 mm），观察目标保持固定，相机模型和视锥随拍摄相机同步。
切换到实际拍摄画面时隐藏相机模型，避免它遮挡画面。
这是可移动的可视化物体，尚未加入相机与组织的碰撞或动力学。
静态检查不会推进组织仿真；退出时保存当前 `camera_state.json`。所有测试均不保存截图。

```cmd
rem 指定拍摄相机位置和观察目标，单位米
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.camera_scene --camera-pos 0.008 -0.078 0.048 --camera-lookat 0.006 -0.006 0.008

rem 不开窗口，检查两种视角并保存相机状态，不保存图片
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.camera_scene --headless
```

`python -m HYC.HYC_Genesis_TEST.rotate_then_cut`、`python -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first`、`python -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first --rotation-input HYC/HYC_Genesis_TEST/inputs/grasped_rotation_large.json` 同样支持这些相机按键，
默认显示第三人称视角；加 `--camera-view camera` 可直接显示实际拍摄画面。
这些动作测试也接受 `--camera-pos` 和 `--camera-lookat`。
`run_window.cmd` 仍使用下文的原有器械操作按键。

## 测试方式

加大夹持后的旋转角度，再保持姿态剪切：

```cmd
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first --rotation-input HYC/HYC_Genesis_TEST/inputs/grasped_rotation_large.json
```

这套测试先夹持、牵拉组织，再分段增加关节角：Roll 15°→30°→45°，Pitch 5°→10°→20°，Yaw 5°→10°→20°。
最终保持 45°/20°/20°，继续执行剪切；开合目标保持关闭，同一个组织会话连续运行。
输入见 `inputs/grasped_rotation_large.json`，也可通过 `--rotation-input` 指定其他旋转 JSON。
空格暂停/继续，Esc 退出；`--phase rotation` 只检查夹持后的大角度旋转，`--headless` 不开窗口，也不保存图片。

本次实际验证保持了 54 个夹持点和原有 84 个核心绑定，旋转阶段组织最大位移约 13.12 mm，后续记录 2 次真实断裂。
大角度改变了组织构型；本次记录的断裂数少于小角度版本的 3 次，不把它解释为组织已完全切离。

先夹持组织，在保持夹持时旋转夹爪，再剪切：

```cmd
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first
```

这套测试在同一个 HYC/组织会话中连续执行：接近、夹持、牵拉 → Roll 10°、Pitch 5°、Yaw 5° → 保持姿态 → 剪刀进入并切割。
旋转时开合目标为关闭，最终关节角保留到切割阶段；剪刀流程保持夹爪底座和关节目标，不重新执行夹持准备。
如果没有抓到组织，或旋转中夹持点数降为 0，测试明确失败。
`summary.json` 记录旋转前后夹持点、旋转中最少夹持点、组织位移、夹爪载荷和真实断裂数。
旋转输入见 `inputs/grasped_rotation.json`。空格暂停/继续，Esc 退出。

```cmd
rem 只检查夹持后的关节旋转
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first --phase rotation

rem 完整无窗口验证，只保存连续真实反馈
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first --headless
```

先测试夹爪关节旋转，再夹持、牵拉并切割组织：

```cmd
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.rotate_then_cut
```

夹爪先移到组织上方，依次执行 Roll 45°→0°、Pitch 30°→0°、Yaw 30°→0°。
显示读取真实 GPU 部件反馈。旋转结束后重建初始组织状态，再运行 `wall-traction` 的夹持、牵拉、剪切、退刀序列。
旋转阶段调整第三人称视角以容纳夹爪与相机；切割阶段恢复第三人称默认观察位置。
实际拍摄相机保持老师的初始位置，按 V 可查看组织近景。空格暂停/继续，Esc 停止；完成后保留最后画面。

```cmd
rem 分开检查两阶段
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --phase rotation
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --phase cutting

rem 无窗口运行；只保存真实反馈轨迹
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --headless
```

结果保存在 `results/rotation-cut-<本地时间>/`：`rotation.jsonl`、`cutting.jsonl`、`run.log` 和 `summary.json`。
关节目标及阶段时长见 `inputs/rotation.json`；输入 dt_s 必须匹配组织会话。

```cmd
rem 只检查 Python、统一配置、外部输入和 CUDA 参数打包，不创建 GPU 会话
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.run --mode python

rem 短全链路：可以切换 kidney，或调整用户帧数
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.run --mode smoke --scene kidney --steps 6

rem 完整验收：包含短检查，再执行 wall 的关闭/开启切割对照、完整动作和切割后重置
.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.run --mode full

rem 打开实际 HYC + 组织 + Genesis 窗口，默认暂停并可手动操作
HYC\HYC_Genesis_TEST\run_window.cmd

rem 在窗口中播放老师的 wall 动作序列
HYC\HYC_Genesis_TEST\run_window.cmd --demo
```

窗口手动模式：`1/2` 选择器械，空格运行/暂停，N 单步，R 重置，Esc 退出；
W/A/S/D 调整底座 XY，`[/]` 调整 Z，J/L 调整 Roll，I/K 调整 Pitch，U/O 调整 Yaw，Z/X 开合，C 切割许可。
预设演示模式支持空格暂停/继续、Esc 退出。

`--config` 和 `--input` 可用于 smoke/window；外部 JSON 的 `dt_s` 必须匹配实际组织帧时长。
`--input` 提供的轨迹不足 `--steps` 时，短检查会失败。
full 使用默认 wall 验收序列，不接受替换场景、配置或输入；需要其他配置时使用 smoke/window。

## 文件和结果

```text
HYC/HYC_Genesis_TEST/
  run.py                 分阶段执行并保存通过/失败报告
  verify_result.py       核对真实反馈、组织表面和 Genesis 内存渲染结果
  run_full_chain.cmd     CMD 测试入口，默认短全链路检查
  run_window.cmd         实际联合窗口
  inputs/smoke.json      外部关节输入模板
  results/<本地时间>/
    report.json          结果、运行命令、耗时、配置/DLL 路径及 SHA256
    python.log           完整 Python 测试输出
    cuda_coupling.log    真实 GPU 耦合检查输出
    genesis_chain.log    联合求解及渲染日志
    feedback.log         结果检查日志
    smoke_input.json     本次实际输入
    coupled/
      trajectory.jsonl   每个用户帧的真实控制/实际状态
      summary.json       最终状态和初始化子步计数
      checks.json        短全链路结果检查
      render_check.json  Genesis 内存渲染检查，只记录形状和对应物理帧
    contact/             full 模式的接触/切割对照轨迹与指标
```

默认每次创建新的结果子目录。`--output` 可指定结果目录，指定已有目录会更新其中同名记录。
失败返回非零退出码，并在 `report.json` 记录失败阶段；日志保留完整输出。
window 模式的通过表示窗口程序正常退出，物理验收由 smoke/full 完成。

HYC 数值参数唯一来源仍为 `HYC/senario_control/parameters/config.toml`。
全链路的 Roll/Pitch/Yaw 当前为指定运动学，组织能反馈实际平移和开合；独立关节力矩动力学不在本次验收范围。
