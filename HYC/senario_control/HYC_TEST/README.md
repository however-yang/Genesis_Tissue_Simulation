# HYC 单步驱动测试

唯一默认配置为 [parameters/config.toml](../parameters/config.toml)。外部场景、组织入口和 CUDA 打包统一使用 `HYC_CONFIG_PATH`；旧路径名称继续兼容。输入 JSON 和默认运行输出已集中到 [external_io](../external_io/README.md) 的 inputs/outputs；本目录保留测试入口，旧结果已统一移入 [archive](../../archive/README.md)。

## 复用老师场景验证 Python 显示

本入口复用 `rendering.EndoscopicView` 的 Genesis 场景、材质、相机和器械模型，移除器官背景。
器械各段读取 `MotionBridge` 提供的独立关节位姿；组织表面更新、接触和原生组织求解器均跳过。

在 VS Code 的 CMD 终端中运行：

```cmd
cd /d C:\Simulation_Study
.\.venv\Scripts\python.exe -B -m HYC.senario_control.HYC_TEST.teacher_scene
```

窗口自动回放 `external_io/inputs/sample_inputs.json`。空格暂停/继续，N 单步，R 重新回放，Q 或 Esc 退出。
默认保留运动配置中的初始底座位姿；灯光和观察角度针对独立器械检查调整。

复现夹爪的指定角度：

```cmd
.\.venv\Scripts\python.exe -B -m HYC.senario_control.HYC_TEST.teacher_scene --grasper-angles 107.43 62.86 64.57 25.18
```

无需打开窗口的显示检查：

```cmd
.\.venv\Scripts\python.exe -B -m HYC.senario_control.HYC_TEST.teacher_scene --snapshot HYC\senario_control\HYC_TEST\results\teacher_python_motion.png
```

## 外部三维运动测试场景

双击本目录的 `run_external_scene.cmd`，或者在项目根目录运行：

```powershell
& '.\.venv\Scripts\python.exe' -B -m HYC.senario_control.HYC_TEST.external_scene
```

场景显示真实夹爪、剪刀和腕部网格，杆体和腕部关节链、局部 XYZ 坐标轴、末端轨迹、地面网格与参考圆环。
Roll、Pitch、Yaw 腕部网格分别绑定对应关节的世界变换；两瓣围绕末端共同铰点开合。
默认平行布局、关节、尺寸和速度限制均来自 `parameters/config.toml`；平行底座位置保存在其 `[external_scene]` 小节。
使用 `--native-layout` 可保留配置中的原始底座位姿，`--config` 可指定其他运动配置。
圆环和地面仅供观察；这个入口测试 Python 运动学，不执行组织接触和 CUDA 物理。

- 选择 `grasper` 或 `scissors`，拖动 Roll、Pitch、Yaw、Opening 滑块，设置目标角。
- `Run / Pause` 连续运行或暂停；`Step` 按外部固定步长执行一次。目标角按器械速度限制逐步到达。
- 线速度、角速度输入世界 XYZ 分量，用逗号分隔，点击 `Apply velocities`，再运行或单步。
- 底座 XYZ 位置同样用逗号分隔，点击 `Set base position`，在下一步应用。
- `Replay JSON` 从初始状态回放 `external_io/inputs/external_scene_inputs.json`：平移、腕部转动、世界旋转、闭合、重新打开。
- `Stop motion` 暂停并暂存零速度及当前关节角；`Reset` 恢复初始状态；`Fit view` 重新框选器械。
- `Cut flag` 暂存剪切标记，在下一步应用；状态栏显示实际角度、目标角度、间隙、步数和累计模拟时间。
- `Save JSON` 保存当前状态和最近 1800 帧到 `external_io/outputs/external_motion.json`，可用 `--output` 指定路径。

拖动三维视图可调整观察方向，滚轮缩放。显示刷新约为 30 帧/秒，每次更新推进一个外部时间步；
默认 `--dt` 为 1/60 秒，模拟时间按步长累计，与显示所用的实际时间分开。
JSON 回放使用输入文件自己的 `dt_s`。传入 `--input HYC/senario_control/external_io/inputs/sample_inputs.json` 可观察原有测试样例。
输入文件格式沿用迁移到 external_io 的样例；绝对四元数可以在 JSON 中使用 `base_quaternion_xyzw` 输入。

生成无需交互的预览图：

```powershell
$env:MPLBACKEND = 'Agg'
& '.\.venv\Scripts\python.exe' -B -m HYC.senario_control.HYC_TEST.external_scene --snapshot '.\HYC\senario_control\HYC_TEST\results\external_scene.png'
Remove-Item Env:MPLBACKEND
```

本目录测试 [instrument_driver/motion_bridge.py](../instrument_driver/motion_bridge.py)。
测试代码显式创建器械并传给驱动；器械创建、配置加载和计时均不在驱动实现中。

```text
HYC_TEST/
├── test_motion_bridge.py  已有实例绑定、外部步长、空间运动、关节及异常输入测试
├── test_external_io.py    输入协议、JSON 读写、输出转换及旧路径兼容测试
├── run_inputs.py          测试调用方：提供实例和步长，读取样例并保存结果
├── external_scene.py      外部三维运动测试台
├── teacher_scene.py       复用老师渲染的运动显示入口
└── results/               测试报告和逐步结果
```

## 驱动调用

```python
from HYC.senario_control.instrument_driver import MotionBridge

# The caller supplies existing instruments.
driver = MotionBridge(grasper, scissors)
state = driver.step({
    "grasper": {"linear_velocity_cm_s": [1, 0, 0], "angular_velocity_deg_s": [0, 0, 30]},
    "scissors": {"opening_deg": 40},
}, dt_s=0.01)
```

完整输入格式、速度保持规则和坐标约定见 [驱动说明](../instrument_driver/README.md)。
`submit()` 只暂存输入；只有 `step()` 才更新状态。
驱动接收每一步的 `dt_s`，自身没有计时器、步数计数器或整段动作执行方法。

## 外部平滑采样

```python
from HYC.senario_control.instrument_control import JointTargets, joint_transition

targets = (
    (grasper, JointTargets(pitch_deg=30, opening_deg=10)),
    (scissors, JointTargets(yaw_deg=-30, opening_deg=40)),
)
for fraction in joint_transition(targets, duration_s=2.0, dt_s=0.01):
    state = driver.step(dt_s=0.01)
```

采样由外部循环控制；驱动只处理每次调用的一步。
测试包含真实关节位置上的转动、两瓣间隙、速度限制、外部平滑采样、输入原子性和输出独立性。
新增检查覆盖绑定已有实例、世界线速度、世界角速度、绝对位姿停止速度，以及错误帧保留已暂存指令。

## 运行

在 `C:\Simulation_Study` 下执行：

```powershell
& '.\.venv\Scripts\python.exe' -B -m unittest HYC.senario_control.HYC_TEST.test_motion_bridge -v
& '.\.venv\Scripts\python.exe' -B -m HYC.senario_control.HYC_TEST.run_inputs
```

样例由测试调用方运行 180 步，每步 1/60 秒，共 3 秒。
`run_inputs.py` 在输出中附加它自己计算的步数和时间；这些字段由调用方维护。
结果默认保存到 `external_io/outputs/sample_motion.json`，历史测试记录见 `results/test_report.md`。
本目录不执行 CUDA 或组织剪切仿真。
