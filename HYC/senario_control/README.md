# 场景控制与器械运动

HYC 自己的参数已集中到 [parameters/README.md](parameters/README.md)，老师原有设置、预设和几何默认值保留在目录外。调用说明标注两者的边界。

[instrument_control](instrument_control/README.md) 专门计算夹爪和剪刀的运动。
[external_io](external_io/README.md) 统一处理外部指令校验、JSON 轨迹读取、运动快照及结果保存。
模拟器、CUDA 适配、物理参数、剪切控制和肾脏场景保留在本层。
老师原有的 endoscopic_tissue 文件保持原样。

```text
senario_control/
├── instrument_control/   器械关节运动、位姿、开合和纯运动插值
├── instrument_driver/    绑定已有器械、管理持续命令、执行单步运动
├── external_io/          外部输入输出接口、inputs 样例和 outputs 运行输出
├── HYC_TEST/             纯器械运动测试、场景入口及历史结果
├── parameters/           配置、默认值、场景解析、CUDA 参数协议与调用说明
├── config.py             parameters.scene 的兼容导入入口
├── commands.py           老师基础字段与 HYC 新增参数的兼容层
├── cutting.py            原有剪切开关与剪刀场景预设
├── motion_feedback.py    依据物理反馈调整退刀起点和驱动目标
├── cuda_adapter.py       器械运动目标到原生 CUDA 接口的适配
├── simulator.py          SimulationInterface 与组织仿真步进
├── kidney.py             肾脏几何和预设动作序列
├── example.py            场景查看及主动运行模拟的命令行入口
└── test_interface.py     接口检查代码
```

## 只计算器械运动

```python
from HYC.senario_control.instrument_control import Grasper, Scissors, JointTargets, load_config

config = load_config("HYC/senario_control/parameters/config.toml")
grasper = Grasper(config.grasper)
scissors = Scissors(config.scissors)
```

器械目录的 `load_config()` 返回 `MotionConfig`，包含器械配置及统一文件的 HYC/场景元数据，不创建组织物理。
单步使用 `set_joint_targets()` → `advance(dt_s)` → `pose()`；
平滑动作使用 `instrument_control.smoothing.joint_transition()`，具体例子见器械目录说明。

外部字典或 JSON 输入可通过 [instrument_driver 的 MotionBridge](instrument_driver/README.md) 接入，
测试结果见 [测试报告](HYC_TEST/results/test_report.md)。
JSON 输入样例和默认运行输出见 [external_io](external_io/README.md)。
驱动入口为 `MotionBridge(grasper, scissors)`，接收已有实例；每步时间间隔由外部传入。

## 接入组织仿真

```python
from HYC.senario_control.simulator import SimulationInterface

with SimulationInterface(config="HYC/senario_control/parameters/config.toml") as simulation:
    simulation.scissors.set_joint_targets(pitch_deg=15, yaw_deg=20, opening_deg=40)
    state = simulation.step_joints()
```

这里的 `SimulationInterface` 才会创建原生会话和执行物理步进。
它调用器械目录计算运动目标，再在本层执行预载限制、CUDA 求解和反馈更新。
`SimulationInterface` 也可以接收器械目录加载的 `MotionConfig`，保留它的 HYC 设置和场景选择；没有显式配置时也读取统一文件。
`parameters.scene.load_config()` 返回带场景和物理参数的 `ScenarioConfig`；本层旧导入和加载器中的旧 TOML 路径继续兼容。

关节实例模式使用 `step_joints()`、不带指令的 `step()` 和 `transition_joints()`；
原有末端动作模式使用 `step(command)`、`transition()` 和 `run_stages()`。
两种模式继续使用原有运动逻辑，关节平滑曲线由纯运动模块提供。

关节的当前控制角与物理求解结果分别保存。
`InstrumentPose` 是运动学目标，`state.command` 是驱动限制后发送的目标；
`state.observation` 和器械的 `feedback` 是实际求解反馈。
当前 CUDA 求解整体平移、开合、组织接触与断裂，Roll、Pitch、Yaw 仍为运动学驱动。
腕部各段的转动惯性、关节力矩、独立碰撞及渲染接入需要后续扩展。

## 肾脏与预设场景

`kidney.py` 维护肾脏与肿瘤几何，以及抓取、牵拉、剪切、退刀、取出的预设动作。
它从器械目录读取共享运动指令和动作类型。
`example.py` 保留场景查看入口：`python -m HYC.senario_control.example --scene kidney`。
