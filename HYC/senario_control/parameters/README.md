# HYC 唯一参数配置

HYC 的可配置数值统一在 [config.toml](config.toml)。外部运动、组织兼容接口和 CUDA 参数打包读取同一个文件；Python 文件只负责类型、合并、校验和转换，不维护另一套 HYC 数值。

老师原有材料、旧刀具、组织形状和场景预设仍保留在目录外。这里不复制老师的参数设置。

## 文件与小节

```text
parameters/
├── config.toml        唯一 HYC 数值文件
├── document.py        读取配置与自定义覆盖合并
├── instruments.py     运动类型、共用关节配置与两把器械的解析
├── settings.py        HYCSettings 类型；默认值从 config.toml 读取
├── scene.py           组织会话配置视图、兼容 Settings 解析
├── cuda_input.py      948 字节 SceneInput 协议和参数打包
├── cuda/              原生 HYC 参数类型及传输协议，无运行默认值
└── paths.py           HYC_CONFIG_PATH 和旧路径兼容映射
```

| config.toml 小节 | 内容 | 读取路径 |
| --- | --- | --- |
| scene | 场景选择 | SimulationInterface / CUDA 场景输入 |
| hyc | 13 个 HYC 平移、开合、接触和导向设置 | 外部配置快照 / 组织适配器 / CUDA 打包 |
| joint_defaults | 关节通用默认值 | JointConfig 与两把器械 |
| instrument_defaults | 基础底座默认值 | InstrumentConfig 和外部平行布局朝向 |
| joints.roll/pitch/yaw/opening | 两把器械共享的关节轴、铰点、限速 | 两把器械 FK 与 CUDA 关节配置 |
| grasper/scissors | 独立尺寸、初始底座；各自关节小节可覆盖共享值 | 外部运动、组织、CUDA |
| external_scene | 纯运动测试台步长和平行布局 | ExternalScene |

重复的两份 TOML 已移除。两把器械需要独立控制的质量、初始角和尺寸保留各自字段，不把不同自由度误合并。夹爪开合上限由最大间隙推导，剪刀最大间隙由开合上限推导。

## 实际调用路径

```mermaid
flowchart TD
    A[config.toml] --> B[document.read_config_document]
    B --> C[instruments.load_config]
    C --> D[Grasper / Scissors / MotionBridge]
    D --> E[ExternalScene / TeacherMotionView]
    B --> F[scene.load_config / resolve_settings]
    G[目录外老师基础设置与场景预设] --> F
    F --> H[SimulationInterface / CudaJointAdapter]
    H --> I[老师 DLL 现有参数接口]
    F --> J[cuda_input.build_scene_input]
    J --> K[scene-input.bin / HYC CUDA kernels]
    L[HYCtissue.load_parameters] --> F
```

`Grasper()`、`Scissors()`、`SimulationInterface()` 的默认配置也来自这个文件。运动视图携带同一 HYC 设置快照，传给 SimulationInterface 时保留这些设置。直接构造器械不再采用原有内置零位：初始角和底座遵循文件。

## 怎么修改

同时改变两把器械的 Pitch 限速：

```toml
[joints.pitch]
axis = [0.0, -1.0, 0.0]
origin_cm = [0.91, 0.0, 0.0]
max_speed_deg_s = 30.0
```

只覆盖剪刀自己的 Pitch：

```toml
[scissors.pitch]
max_speed_deg_s = 15.0
```

修改 HYC 开合和导向：

```toml
[hyc]
jaw_speed_cm_s = 0.8
scissors_jaw_mass_kg = 0.009
scissors_guided = false
```

实际修改时保留 config.toml 的其他字段。通过 `--config custom.toml` 指定的自定义文件可以只写覆盖值；加载器在同一默认配置上合并。

修改文件后重新加载配置并重建器械/会话。已经创建的对象保留当前状态，不自动重置。显式 Settings 或自定义文件的 [physics] 仍可覆盖值，且两者互斥；老师的基础默认定义仍在目录外。

## 入口示例

```python
from HYC.senario_control.parameters import HYC_CONFIG_PATH
from HYC.senario_control.parameters.instruments import load_config as load_motion
from HYC.senario_control.parameters.scene import load_config, resolve_settings
from HYC.HYCtissue.native_backend import load_parameters

motion = load_motion(HYC_CONFIG_PATH)
scene = load_config(HYC_CONFIG_PATH)
tissue = load_parameters(HYC_CONFIG_PATH)
runtime = resolve_settings(scene)
```

外部测试台的平行布局来自 external_scene；`--native-layout` 直接使用 grasper/scissors 的底座。手动采样步长来自 external_scene.dt_s；JSON 回放中的 dt_s 是输入轨迹的显式覆盖。组织物理的 dt/substeps 仍由目录外兼容 Settings 提供。

## 组织接口实际生效的 HYC 设置

CudaJointAdapter 在原有初始化和命令接口处映射同一配置：

- LCS_SetToolDynamics：夹爪质量、刚度、阻尼、最大驱动距离。
- LCS_SetJawDynamics：夹爪开合质量、刚度、阻尼、速度。
- LCS_SetInstrumentControl：夹爪导向。
- LCS_SetContactModel：接触代理半径。
- LCS_SetScissors：剪刀开合速度、开合质量和导向，末端模式/关节模式一致。

当前旧组织 DLL 没有开合速度倍率设置入口，内部固定为 4。若组织路径配置其他倍率，适配器明确拒绝；HYC 独立 CUDA 支持其他倍率。这里统一参数来源，不增加新的 DLL 能力或组织耦合算法。

## 兼容与边界

- MOTION_CONFIG_PATH / SCENE_CONFIG_PATH 都是 HYC_CONFIG_PATH 的兼容别名。
- 原有两份配置及更早目录的文件路径通过 load_config 转向 config.toml。
- 旧 Python 类型/加载器入口和原生 include 继续兼容。
- HYCtissue 的 Settings/Observation/Surface 类型仍共享老师协议；新增 load_parameters 读取统一配置但不创建物理会话。
- 独立 CUDA 参数仍通过 SceneInput 传递，当前没有把 HYC kernels 接入主 DLL。
- 动态输入 JSON 和默认运行输出放在 [external_io](../external_io/README.md) 的 inputs/outputs；旧 HYC_TEST 结果已统一移入 [archive](../../archive/README.md)。这些数据不属于默认参数副本。

## 验证

测试覆盖统一路径、重新加载、单参数跨运动/组织/CUDA 传播、组织原生接口参数映射、旧路径兼容、老师参数边界及不可用接口明确拒绝。默认 948 字节 CUDA 参数包与合并前完全一致。

## 老师灯光配置补充（2026-12-06）

本目录新增 render.toml（正式灯光倍率值源）、render.py（纯读取/校验）和 ui_schema.py（控件描述），供老师快照的 RenderService 与 UI.teacher 共用。当前仅支持 lighting.gain，范围 0.25–4.0，默认倍率 1.0；实际强度按老师冻结基线计算。HYC/render_contracts.py 提供共享纯数据协议。

这些文件与原 config.toml 分域，不修改原 HYC 物理/器械配置或 CUDA 参数包。灯光最小闭环及 50 次实际应用验收见[记录](../../../UI/docs/teacher-light-connection-2026-12-06.md)。上文原参数目录说明保留。
