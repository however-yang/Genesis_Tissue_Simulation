# HYC 当前运动全链路调用说明

日期：2026-12-03。本文按当前源码说明已经实现的调用链、数据和测试入口。
统一输入实现与运行场景分别见 [输入实施记录](/C:/Simulation_Study/HYC/docs/input_integration_implementation.md) 和 [JSON 场景目录](/C:/Simulation_Study/HYC/test_scenarios/README.md)。

## 1. 先理解这三个阶段

HYC 的运动分为 **输入暂存、时间推进、实际状态回传**。

1. `input_motion(receiver, payload)` 检查并合并指令，放入 InputContext，不推进时间或改变器械实际状态。
2. `driver.step()` 消费指令并推进一个用户帧。Python 模式由 Python 推进关节；coupled 模式由 CUDA 子步推进关节和组织。
3. 接受帧返回给外部程序或显示层；下一次外部输入可以根据这份反馈生成新目标。

`driver.submit(payload)` 是统一输入函数的兼容包装。`driver.step(payload)` 是便捷调用，内部先走同一输入规则，再推进这一帧。
应选择“input_motion 后 step”或“直接 step(payload)”的一种调用方式，避免把一次调度误写成两次 step。

```python
from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion

def controller(frame):
    return {"grasper": {"pitch_deg": 10.0}, "is_cutting": False}

with ExternalMotionDriver(mode="coupled", scene="wall") as driver:
    receipt = input_motion(driver, controller(driver.frame))
    # receipt 表示指令已暂存，此时用户帧和原生子步均未增加。
    frame = driver.step(include_surface=False)
    print(frame.step, frame.native_substeps)
    print(frame.controls[0].actual_hinge_cm)
```

字典通过内存对象传递，没有 JSON 编解码。JSON 是文件或文本输入的一种来源适配。
自动回调注册和跨线程输入队列尚未接入；当前外部函数由调用方显式调用，再把返回值交给统一入口。

## 2. 主链路总图

```mermaid
flowchart TD
    A[外部函数 / JSON 场景 / stdin / 键盘] --> B[input_motion 校验、合并、暂存]
    B --> C[共享 InputContext]
    C --> D[ExternalMotionDriver.step]
    P[parameters/config.toml] --> D
    D --> M{mode}
    M -->|python| E[MotionBridge.step]
    E --> E1[apply_inputs 更新底座目标与关节目标]
    E1 --> E2[Python advance 推进控制角]
    E2 --> E3[pose 与 snapshot]
    E3 --> O1[PythonMotionFrame]
    M -->|coupled| F[CoupledSession.step]
    F --> F1[apply_inputs 更新底座目标与关节目标]
    F1 --> F2[instrument_commands 数值打包]
    F2 --> G[LCS_HYC_Submit]
    G --> H[LCS_Step / CUDA 物理子步]
    H --> H1[HYC 关节推进与 FK]
    H1 --> H2[工具预测、组织接触、夹持与材料求解]
    H2 --> H3[子步切割与拓扑更新]
    H3 --> I[Finalize / 接触修复]
    I --> J[observe / LCS_HYC_Read]
    J --> K[同步 Python 镜像并生成 CoupledFrame]
    K --> O2[外部程序 / JSONL 反馈]
    K --> V[CoupledView / Genesis / OpenCV]
```

图中 input_motion 后调用 step 是显式暂存方式。stdin 等使用 step(payload) 时，暂存发生在该 step 内部，执行规则相同。
两种模式每次只走各自的一个分支，不把 Python 和 CUDA 的关节 advance 串起来执行。

## 3. 初始化：建立参数、器械和会话

公共会话入口是 [ExternalMotionDriver](/C:/Simulation_Study/HYC/HYC_External_Driver/driver.py)。

| 项目 | Python 模式 | coupled 模式 |
| --- | --- | --- |
| 器械配置 | parameters.instruments.load_config | parameters.scene.load_config / resolve_settings |
| 参数数值源 | [config.toml](/C:/Simulation_Study/HYC/senario_control/parameters/config.toml) | 同一配置与组织场景设置 |
| 器械实例 | Grasper / Scissors | Grasper / Scissors 的 Python 镜像与原生工具状态 |
| 执行对象 | MotionBridge | CoupledSession → HycTissueBackend |
| 原生 DLL | 不创建原生会话 | [LiverCudaSim.dll](/C:/Simulation_Study/HYC/HYCtissue/native/bin/LiverCudaSim.dll) |
| 输入上下文 | MotionBridge 持有 | 外层驱动、CoupledSession、内部 MotionBridge 共享同一对象 |

耦合初始化会建立组织网格、上传材料/器械几何、检查 ABI，并通过 build_scene_input 与 LCS_HYC_Init 建立 HYC 控制状态。
初始化允许计算 Python 的初始器械位姿，用于几何设置；正常耦合帧不调用 Python 关节 advance。
没有显式 config 时，CoupledSession 会按选定场景的初始命令对齐器械；显式 config 时使用该配置的初始器械位姿。

Python API 的 ExternalMotionDriver 默认 mode="python"，命令行 CLI 默认 mode="coupled"。调用测试时建议明确写出 mode。
`--case` 选择运动指令轨迹，`--scene` 选择 coupled 模式中的组织场景；二者是不同概念。

## 4. 输入从哪里进入

[input.py](/C:/Simulation_Study/HYC/senario_control/instrument_driver/input.py) 是统一的输入与待执行状态实现。
InputContext 持有配置范围、两把器械的 pending 指令、持续速度和待执行切割许可；不持有物理时钟或 DLL。

| 输入来源 | 进入主链的方式 |
| --- | --- |
| 外部 Python 函数 | 返回 Mapping，调用 input_motion(driver, payload) |
| 直接 API | submit(payload) 或 step(payload) 内部使用统一入口 |
| --case / --input | load_sequence 预检所有阶段，replay 每阶段调用一次 input_motion，再执行该阶段 steps 次 step |
| --stdin | 每个非空文本行通过 step(line) 进入严格 JSON 解析，推进一个用户帧 |
| 键盘 | manual_input 生成 Mapping，submit 暂存；运行或按 N 时才 step |
| 老师预设动作 | run_stages 插值，endpoint_payload 转成底座/开合目标，再进入统一输入 |

文件回放在开始前加载和校验；不会每帧把内存命令再序列化成 JSON。Python CLI 目前会先读取文件取得 dt_s，replay 再加载/预检一次，这属于启动阶段处理。
预设动作在 Python 中做目标插值和几何转换，这些结果是控制目标，不是组织接触已经求解出的实际位置。

位置用 cm，关节角用 deg，线速度用 cm/s，底座角速度用 deg/s，时间用 s。
底座四元数为 xyzw；angular_velocity_deg_s 表示世界轴下的底座角速度，不是 Roll/Pitch/Yaw 的关节速度。
同一输入中，绝对位置与线速度互斥，绝对四元数与底座角速度互斥。速度持续到被替换/置零，绝对位姿取消对应速度。
两把器械与切割许可全部合法后才一起暂存；未知字段、非法范围、重复 JSON 键和非有限值都会拒绝整条输入。

## 5. Python 模式的一帧

```text
ExternalMotionDriver.step
  → MotionBridge.step
    → apply_inputs(consume=False)
      → 有新 payload 时 input_motion
      → 读取 pending，按 dt_s 积分底座目标并设置关节目标
    → grasper.advance(dt_s)
    → scissors.advance(dt_s)
    → snapshot → build_motion_snapshot → instrument.pose
    → 确认消费一次性指令，保留持续速度
  → 更新用户帧与模拟时间
  → PythonMotionFrame
```

关节按配置的最大角速度接近目标，pose 计算父子变换。该模式用于纯运动、输入协议和几何检查，不求组织接触。
无新 payload 的 step 直接消费已有命令，不重复解析 pending。API 未指定 dt_s 时使用 external_scene.dt_s；JSON CLI 未指定 --dt 时使用文件步长。

## 6. coupled 模式的一帧

入口：[CoupledSession.step](/C:/Simulation_Study/HYC/HYCtissue/coupling.py:233)。

### 6.1 Python 只准备这一帧的目标

1. 保存 pending 与 Python 器械检查点。
2. MotionBridge.apply_inputs(..., consume=False) 更新底座目标和关节 target，不调用 Python advance。
3. instrument_commands 把两把器械的底座 position/quaternion、四个目标角和切割许可打包为 HycCommand。
4. HycTissueBackend.step_hyc 调用 LCS_HYC_Submit，再设置重力、调用 LCS_Step。

当前每把 HycCommand 为 48 字节，两把一起是 96 字节数值结构。提交给 DLL 的不是 JSON。

### 6.2 原生层拥有物理子步循环

[plugin_api.cpp](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/src/plugin_api.cpp) 提供 Python ctypes 调用的 C ABI。

```text
LCS_HYC_Submit → xpbd_hyc_submit → 上传两把器械的目标
LCS_Step
  → recon_prepare_contact_surface
  → physics_step(dt)
    → xpbd_begin_frame
    → 对每个物理子步：
      → xpbd_substep
        → hycAdvance / k_HycAdvance
        → advanceJoint → forwardKinematics → toolPose
        → k_HycPredict → predictToolNative
        → 组织材料、接触、夹持、工具实际位置/gap 迭代
      → cut_ribbon_tick
      → 若切割改变表面，必要时在下一子步前重建/重新绑定接触
    → 完成帧与检查原生错误
  → 提交夹持拓扑并更新粒子旋转
```

HYC 控制接入位于 [hyc_integration.cuh](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/hyc_integration.cuh)，组织/接触分派位于 [xpbd_solver.cu](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/xpbd/xpbd_solver.cu)。
CUDA 在一个用户帧内插值底座姿态，并按子步时长推进关节控制角。目标供原有工具预测，组织与工具在同一子步耦合。
原生层仍会小规模回读子步目标/接受状态以维护夹持锁存、剪刀和图元数据；物理子步之间没有 Python 回读再推进关节的往返。

### 6.3 收尾、反馈与接受帧

```text
LCS_Finalize
  → 更新粒子旋转、重建表面、提交夹持拓扑
LCS_RefineContactSurface（配置启用时）
  → 对重建后接触做局部修复，不新增用户帧
observe
  → 组织节点、核心标记、实际铰点/gap、剪刀、载荷等观测
controls → LCS_HYC_Read → k_HycFeedback
  → HYC 控制角/目标/速度，以及 commanded/actual 部件矩阵
CoupledSession._sync
  → 更新 Python 镜像和器械反馈
surface（include_surface=True 时）
  → 回读表面位置、法向、索引与材质辅助数据
确认消费输入，更新 step_count，返回 CoupledFrame
```

observe 和 surface 的共享实现来自 [本地教师依赖 native_backend.py](/C:/Simulation_Study/HYC/teacher_dependencies/endoscopic_tissue/native_backend.py)。
include_surface=False 省去 Python 表面回读，但原生 Finalize 仍会维护接触/切割所需的重建几何。

## 7. 目标、控制角与实际位姿怎么区分

| 数据 | 当前含义 |
| --- | --- |
| InputContext.pending | 尚未应用的输入；暂存不改变器械 |
| targets_deg | 关节目标角 |
| angles_deg / velocities_deg_s | 按角速度上限推进的控制角及其速度，当前不是受接触力矩求解的腕部动力学状态 |
| commanded | 控制角和底座生成的 FK 位姿 |
| drive_target_cm | 交给工具驱动的末端目标，可能包含预载限制 |
| actual_hinge_cm / actual_gap_cm | 原生工具与组织接触后的实际铰点和开度 |
| actual | 用控制构型及实际 gap 重建，再整链平移到实际铰点的显示矩阵 |
| base | 受控底座变换；应与 actual 部件矩阵的接触平移修正分开理解 |

当前组织可以影响工具平移和开合；Roll/Pitch/Yaw 仍为指定运动学，尚未求解关节惯性、驱动力矩和接触反力矩。
actual 矩阵中的“实际”主要体现平移和 gap 修正，并不证明三轴腕部已拥有受力转动。
两瓣开合是一个独立运动，Opening 与 gap 为同一开合的两种表示。惯性/力矩与自由度候选见 [相关 Runbook](/C:/Simulation_Study/HYC/docs/lagrange_multiplier_runbook.md)。

## 8. 反馈如何显示，时钟由谁持有

[CoupledView.update_frame](/C:/Simulation_Study/HYC/HYCtissue/coupled_view.py:22) 更新组织表面并使用 actual 矩阵放置杆体、腕部和两瓣。
[rendering.py](/C:/Simulation_Study/HYC/HYCtissue/rendering.py) 将网格送给 Genesis 相机渲染，再做图像后处理；MotionViewer/固定相机场景负责 OpenCV 窗口。
这条显示路径没有再次调用 Genesis scene.step 来求解同一组织。反馈 FK 重建和显示放置不推进 HYC 关节时钟。

当前默认组织帧 dt=1/30 s、3 个物理子步，子步 h=1/90 s。sample/external-scene 的 JSON 是 1/60 s，适合 Python 模式；组织模式会拒绝不匹配的步长。
初始化执行一个组织帧，因此初始用户 step=0/time_s=0 时，native_substeps 通常已经为 3；第一个用户帧后为 6，第二帧为 9。
模拟时间由用户帧数乘 dt_s 得到，native_substeps 包含初始化，两种计数不能直接比较成重复求解。
模拟时间也不等于现实运行速度；窗口事件等待、GPU 求解和显示都会影响现实耗时。

物理尚未开始且原生会话仍可用时，输入、float32 打包或提交失败恢复 pending 与 Python 检查点。原生会话已不可用、进入物理步进后发生错误，或接受物理后读取表面失败时，会停止会话，避免重放已执行子步。
close/reset 使旧 InputContext 失效；重置重新初始化组织、器械和控制状态。

## 9. 哪些入口是兼容或独立测试

主入口为 HYC.HYC_External_Driver / HYC.test_scenarios；组织与显示实现集中在 HYC.HYCtissue。
旧包名 HYC_External_Driver、HYCtissue 等经 compat 转发到 HYC 内同一实现，旧 JSON 文件路径也映射到 test_scenarios。
旧 SimulationInterface.step_joints 仍是“Python 推进关节/FK → CudaJointAdapter 求组织”的另一路接口，当前主 coupled 分支不调用它。
HYC/native/vendor/cuda/HYC_movecontrol 用于独立 CUDA 运动测试；主组织 DLL 接入的是 HYC/HYCtissue/native/vendor/cuda 下的集成路径。

## 10. 命令行：从最短测试到真实组织

在 VS Code 的 **CMD 终端**执行，直接使用项目 Python，不创建或调用 .cmd 文件：

```cmd
cd /d C:\Simulation_Study
set "HYC_PY=C:\Simulation_Study\.venv\Scripts\python.exe"

rem 查看 8 份场景，不创建驱动会话
"%HYC_PY%" -B -m HYC.test_scenarios --list-cases

rem 纯输入/运动链路：3 帧短场景
"%HYC_PY%" -B -m HYC.test_scenarios --case smoke --mode python --headless

rem 实际 CUDA / 组织：3 帧短链路
"%HYC_PY%" -B -m HYC.test_scenarios --case smoke --mode coupled --scene wall --headless

rem 实际组织中的 Roll / Pitch / Yaw 指令回放
"%HYC_PY%" -B -m HYC.test_scenarios --case external-motion --mode coupled --scene wall-traction --headless

rem 同一链路带实时显示，结束后 Esc 退出
"%HYC_PY%" -B -m HYC.test_scenarios --case smoke --mode coupled --scene wall
```

需要在测试代码中显式调用 input_motion 和 driver.step 并默认显示窗口时，使用 [专用接口测试入口](/C:/Simulation_Study/HYC/test_scenarios/interface_demo.py)：

```cmd
"%HYC_PY%" -B -m HYC.test_scenarios.interface_demo --case external-motion --scene wall-traction
"%HYC_PY%" -B -m HYC.test_scenarios.interface_demo --case smoke --scene wall
```

该入口直接调用两个公共接口，不经 replay/submit 包装；默认 coupled 并显示窗口，--headless 才禁用窗口。
窗口序列回放默认从第 0 帧暂停，N 单步、空格播放/暂停、Esc 退出；--autoplay 自动开始。先点击画面并切换英文输入，避免中文输入法拦截 N。
直接在命令中调用 input_motion 与 driver.step 的版本、60 帧数值和画面检查见 [运动播放检查记录](/C:/Simulation_Study/HYC/docs/motion_playback_check.md)。

全部 JSON 指令回放（纯 Python）：

```cmd
for %S in (sample external-scene external-motion smoke rotation grasped-rotation grasped-rotation-large kidney-twist) do "%HYC_PY%" -B -m HYC.test_scenarios --case %S --mode python --headless
```

grasped_rotation 与 twist JSON 仅包含转动阶段。验证真实夹持时使用专用入口先取得组织，不用普通 --case 回放代替：

```cmd
rem 取得组织后做小幅转动
"%HYC_PY%" -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first --phase rotation --rotation-input C:\Simulation_Study\HYC\test_scenarios\grasped_rotation.json --headless

rem 肾脏夹持后做三轴往返转动
"%HYC_PY%" -B -m HYC.HYC_Kidney_TEST --phase rotation --headless

rem 肾脏夹持、扭动、剪切、退刀完整流程
"%HYC_PY%" -B -m HYC.HYC_Kidney_TEST --phase full --headless
```

专用组织入口会保存原有日志和数值结果；headless 表示没有窗口，部分阶段仍会渲染检查，不保存截图。
全部场景、步长和其他命令见 [test_scenarios/README.md](/C:/Simulation_Study/HYC/test_scenarios/README.md)。

## 11. 命令行：回归测试

```cmd
rem 输入、纯 Python、JSON、stdin、场景与兼容检查
"%HYC_PY%" -B -m unittest HYC.senario_control.HYC_TEST.test_input_integration HYC.senario_control.HYC_TEST.test_external_io HYC.senario_control.HYC_TEST.test_motion_bridge HYC.HYC_External_Driver.test_driver HYC.HYC_External_Driver.test_cli HYC.HYC_External_Driver.test_scenarios HYC.tests.test_layout -q

rem 真实 CUDA 推进、实际状态、重置/故障与反馈渲染
"%HYC_PY%" -B -m unittest HYC.HYCtissue.test_coupling HYC.HYC_External_Driver.test_coupled_driver -q
```

GPU 测试需要当前项目环境、显卡和集成 DLL；反馈测试会在内存中渲染，不保存截图。
本文依据 2026-12-03 的源码核对编写；既有测试记录见输入实施报告和场景 README，本次文档编写没有重新执行完整测试或长期组织序列。

## 12. 按问题定位文件

| 问题 | 首先查看 |
| --- | --- |
| 字段、范围、JSON 错误、pending 合并 | instrument_driver/input.py 与 external_io/motion_input.py / json_io.py |
| 底座速度积分、目标消费 | instrument_driver/motion_bridge.py |
| 模式、步长、JSON 阶段和用户时钟 | HYC_External_Driver/driver.py / cli.py |
| Python 到 DLL 参数、ABI、失败边界、反馈 | HYCtissue/coupling.py |
| CUDA 控制角、FK、目标与实际工具连接 | HYCtissue/native/vendor/cuda/hyc_integration.cuh / HYC_movecontrol/joints.cuh |
| 实际工具平移/gap 与组织材料/接触 | grasp/tool_coupling.cuh / xpbd/xpbd_solver.cu |
| 子步循环与切割时机 | physics.cu / cut.cu / plugin_api.cpp |
| 表面读取与器械/相机显示 | native_backend.py / coupled_view.py / rendering.py |

性能分段、当前测量及优化边界见 [全链路性能 Runbook](/C:/Simulation_Study/HYC/runbooks/chain_performance/RUNBOOK.md)。
