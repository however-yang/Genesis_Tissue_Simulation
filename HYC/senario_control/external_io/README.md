# HYC 外部输入与输出

本目录提供共享格式校验、严格 JSON 解析、轨迹预检、状态快照和结果保存。正式运动输入通过 [input_motion](../instrument_driver/input.py) 统一校验、合并和暂存；参数数值仍在 [parameters/config.toml](../parameters/config.toml)，MotionBridge 消费输入，CoupledSession 将目标交给原生组织求解。

```text
external_io/
├── __init__.py       公共接口导入入口
├── paths.py          默认输入输出路径、两个旧输入路径的兼容映射
├── motion_input.py   字典指令校验、四元数归一化、可选关节范围检查
├── sequence.py       dt_s / stages 轨迹加载与校验
├── motion_output.py  器械快照、录制元数据格式
├── json_io.py        严格 JSON 读取、CPU 数据转换与文件保存
└── outputs/          默认运行输出，生成的文件不加入 Git
```

原有输入 JSON 已集中到 [HYC/test_scenarios](/C:/Simulation_Study/HYC/test_scenarios/README.md)，INPUT_ROOT 与默认输入常量指向该目录；旧文件路径保持读取兼容。

## 当前调用路径

```mermaid
flowchart TD
    A[外部字典或 inputs/*.json] --> B[external_io 校验和读取]
    B --> U[input_motion 校验合并暂存]
    U --> C[调用方调度 MotionBridge / CoupledSession.step]
    P[parameters/config.toml] --> I[调用方创建 Grasper / Scissors]
    I --> C
    C --> D[instrument_control 单步运动计算]
    D --> E[external_io.build_motion_snapshot]
    E --> F[场景显示或调用方]
    F --> G[build_recording / write_json]
    G --> H[outputs/*.json 或指定路径]
    T[组织求解器返回的 CPU Observation] --> G
```

`run_inputs.py`、`external_scene.py`、`teacher_scene.py` 和 HYCtissue 回放使用共享轨迹预检；后一阶段非法时第一帧之前拒绝。
文件与标准输入文本使用同一严格 JSON 规则；直接字典输入不进行 JSON 编解码。持续命令由 InputContext 持有，计时与调度仍由驱动或调用方负责。

## 输入接口

```python
from HYC.senario_control.external_io import load_sequence, normalize_motion_input
from HYC.senario_control.instrument_driver import MotionBridge

# grasper 和 scissors 是调用方按统一配置创建的已有实例。
driver = MotionBridge(grasper, scissors)
sequence = load_sequence(instruments={"grasper": grasper, "scissors": scissors})
for stage in sequence["stages"]:
    driver.submit(stage["input"])
    for _ in range(stage["steps"]):
        state = driver.step(dt_s=sequence["dt_s"])

# 只校验外部字典，不推进器械；driver 自身也会调用这一校验。
validated = normalize_motion_input({"grasper": {"pitch_deg": 15.0}})
```

轨迹文件格式：

```json
{
  "dt_s": 0.016666666666666666,
  "stages": [
    {
      "name": "move",
      "steps": 60,
      "input": {
        "grasper": {"linear_velocity_cm_s": [1.0, 0.0, 0.0]},
        "scissors": {"opening_deg": 40.0},
        "is_cutting": false
      }
    }
  ]
}
```

支持 `grasper`、`scissors` 和布尔 `is_cutting`。器械字段为 `base_position_cm`、`base_quaternion_xyzw`、`linear_velocity_cm_s`、`angular_velocity_deg_s`、`roll_deg`、`pitch_deg`、`yaw_deg`、`opening_deg`，坐标约定见 [驱动说明](../instrument_driver/README.md)。同帧绝对位置与线速度互斥，绝对朝向与角速度互斥。

`dt_s` 必须为有限正数，每个阶段的 `steps` 必须为正整数。输入校验拒绝未知字段和非有限数，关节范围取自调用方提供的器械。`load_sequence()` 允许空阶段列表，具体场景可以要求至少一个阶段。

## 输出接口

```python
from HYC.senario_control.external_io import build_recording, write_json
from HYC.senario_control.external_io.paths import EXTERNAL_SCENE_OUTPUT_PATH

record = build_recording(driver.snapshot(), step=1, time_s=0.01, frames=[])
write_json(EXTERNAL_SCENE_OUTPUT_PATH, record)

# 若调用方已取得组织求解器的实际 CPU 反馈，可一起序列化：
# write_json("feedback.json", {"motion": driver.snapshot(), "observation": observation})
```

运动快照包含关节控制状态、底座和部件变换、间隙、杆体端点及剪切标记。它表示运动学状态；实际组织反馈须由物理模块取得并显式传入。`json_io` 支持 CPU NumPy 数组、标量、dataclass（如 `Observation`）和 `Path`，不执行 DLL 调用或 GPU 回读。

`run_inputs` 保持原有逐帧数组格式，每帧附加调用方维护的 `step`、`time_s` 和 `stage`。`ExternalScene.save()` 输出 `state`、`frames`、`step`、`time_s` 和 `history_limit_frames`，保存当前状态及最近 1800 帧。

JSON 读取接受 UTF-8 和 BOM，拒绝重复键及 NaN/Infinity。文件保存先完成全部序列化检查，再通过同目录临时文件原子替换目标；格式错误不会覆盖已有记录。

## 文件位置与兼容

- 命令行运动样例默认读取 `inputs/sample_inputs.json`，输出 `outputs/sample_motion.json`。
- 外部三维场景默认读取 `inputs/external_scene_inputs.json`，输出 `outputs/external_motion.json`。
- `--input` 和 `--output` 可以指定其他文件。
- 两个原有 `HYC_TEST` 输入路径通过 `read_json()` / `load_sequence()` 映射到新位置；直接用系统文件接口读取旧路径需要更新路径。
- 已有 `HYC_TEST/results` 历史结果已集中到 [archive/test-results/HYC_TEST](../../archive/test-results/HYC_TEST/results/)；新图像仍由渲染入口的 `--snapshot` 参数保存。

当前提供字典和本地 JSON 文件接口，未新增网络、串口服务或组织物理耦合。
