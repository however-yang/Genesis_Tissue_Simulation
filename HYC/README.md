# HYC 输入到输出的完整项目

HYC 的输入、配置、Python 运动、CUDA 运动、组织耦合、Genesis 显示、测试和结果集中在本目录。老师原项目仍在 `C:/Simulation_Study/endoscopic_tissue`；HYC 实际运行读取这里的老师依赖副本。

当前运动的逐层调用、状态含义及测试命令见 [运动全链路调用说明](docs/motion_call_chain.md)。

2026-12-06：HYC 与老师 v5 的入口、器械指令、DLL、状态和显示差异见[入口归一化评估](docs/entry_normalization_assessment.md)，分阶段整合见[归一化 Runbook](runbooks/entry_normalization_runbook.md)。目标是 HYC 单一物理会话接老师显示并复用 UI；当前只完成文档设计，新组合入口和新版工具迁移尚未实施，现有入口保持原行为。

```text
HYC/
├── senario_control/       HYC 场景控制与组织适配层
│   ├── external_io/       输入校验、JSON 读写、inputs/outputs
│   ├── parameters/        唯一 HYC 数值配置 config.toml
│   ├── instrument_control/  关节、位姿、纯 Python 运动
│   ├── instrument_driver/   input_motion 统一暂存、MotionBridge 单步消费
│   └── HYC_TEST/          纯运动测试、显示入口、独立 CUDA 测试
├── HYC_External_Driver/   外部 API、标准输入、JSON 回放与键盘入口
├── test_scenarios/        8 份现用 JSON 场景、--case 命令行入口与调用说明
├── legacy_entries/        集中的旧包初始化转发和兼容启动脚本
├── HYCtissue/            HYC/组织原生耦合、独立 DLL、Genesis 显示与资产
├── native/vendor/cuda/HYC_movecontrol/  独立 HYC CUDA 运动模块
├── HYC_Genesis_TEST/      Genesis 链路、相机、旋转后切割测试及结果
├── HYC_Kidney_TEST/       肾脏测试、输入与结果
├── teacher_dependencies/  老师依赖副本，与 HYC 参数分开
├── flowcharts/           历史架构图的归档索引
├── tests/                目录独立性、兼容及依赖完整性检查
├── verification/         当前检查入口与最近整理验证
├── archive/              统一历史归档：旧源码快照、构建、报告、结果和架构图
├── paths.py              原 HYC 文件路径的兼容映射
└── compat.py             原 Python 导入入口的薄转发
```

## 现在的调用链

```mermaid
flowchart TD
    A[外部函数 / 字典 / JSON / 标准输入 / 键盘] --> B[input_motion 校验合并暂存]
    B --> C[HYC_External_Driver]
    P[parameters/config.toml] --> C
    C --> D{运行模式}
    D -->|python| E[MotionBridge.step / instrument_control]
    E --> O[运动学状态]
    D -->|coupled| F[HYCtissue.CoupledSession]
    F --> G[LCS_HYC_Init / Submit / GetState]
    G --> H[HYCtissue 独立 DLL：HYC 运动 + 组织物理子步]
    H --> I[实际器械状态 / Observation / Surface]
    I --> J[CoupledView / Genesis 显示]
    I --> K[JSON / JSONL / 返回给调用方]
    O --> K
    T[teacher_dependencies 中的协议、几何和场景副本] --> F
```

纯 Python 模式输出运动学状态。耦合模式把 HYC 关节运动放入组织子步，组织修正实际平移和开合；Roll/Pitch/Yaw 的关节惯性和接触力矩仍未求解。

## 启动与调用

在 `C:/Simulation_Study` 下使用现有项目解释器：

```powershell
# 实际 HYC/组织窗口，初始暂停，接收键盘控制
& '.\.venv\Scripts\python.exe' -B -m HYC.HYC_External_Driver

# 纯 Python 运动回放
& '.\.venv\Scripts\python.exe' -B -m HYC.test_scenarios --mode python --case external-motion

# 实际组织耦合，前三帧，无窗口
& '.\.venv\Scripts\python.exe' -B -m HYC.test_scenarios --headless --case smoke --steps 3

# 固定相机肾脏场景入口
& '.\.venv\Scripts\python.exe' -B -m HYC.HYC_Kidney_TEST
```

也可直接运行 `HYC/HYC_External_Driver/run.py` 或 `HYC/HYC_Kidney_TEST/run.py`。核心 API 示例：

```python
from HYC.HYC_External_Driver import ExternalMotionDriver

with ExternalMotionDriver(mode="coupled", scene="wall") as driver:
    frame = driver.step({"grasper": {"pitch_deg": 10}, "is_cutting": False})
    print(frame.observation.grip_points)
```

参数文件在 [config.toml](senario_control/parameters/config.toml)。输入输出协议见 [external_io](senario_control/external_io/README.md)，外部驱动见 [HYC_External_Driver](HYC_External_Driver/README.md)，组织耦合见 [HYCtissue](HYCtissue/README.md)。

## 老师依赖副本

[teacher_dependencies](teacher_dependencies/README.md) 保存原生协议、组织网格、器械几何、场景预设、渲染代码、资产、旧组织 DLL 和独立 HYC CUDA 所需的头文件。HYC 代码显式导入 `HYC.teacher_dependencies.endoscopic_tissue`；运行不会退回原老师目录。

Genesis、NumPy、SciPy、OpenCV 等框架仍使用项目 Python 环境，CUDA 使用现有工具链。这里复制老师应用代码依赖，没有复制 `.venv` 或整套第三方引擎。

## 原入口兼容

原 `HYCtissue`、`HYC_External_Driver`、`HYC_Genesis_TEST`、`HYC_Kidney_TEST` 和 `endoscopic_tissue.senario_control` 导入名保留薄转发。实现与类型均加载自 HYC，原位置不保留第二套参数或计算逻辑。
2026-12-04 将工作区根目录的四组初始化与启动兼容文件集中到 [legacy_entries](legacy_entries/README.md)。导入 HYC 后，旧导入名在本进程内自动转发；旧顶层导入优先的程序需将 legacy_entries 加入 PYTHONPATH，具体命令见该目录说明。

原 HYC 配置和输入路径通过加载器映射到新位置。直接使用 `open()` 等系统文件接口时，应使用新路径。历史结果、原始输入文件内容和 DLL 均已保留；旧构建缓存只归档，不作为新构建目录使用。

## 原生构建

当前独立 DLL 位于 `HYCtissue/native/bin/LiverCudaSim.dll`。需要重新编译时，在配置好 MSVC/CUDA 的终端创建新的构建目录：

```powershell
cmake -S HYC/HYCtissue/native -B HYC/HYCtissue/native/build -DCMAKE_BUILD_TYPE=Release
cmake --build HYC/HYCtissue/native/build --config Release
```

独立运动测试的 CMake 入口是 `senario_control/HYC_TEST/cuda_movecontrol`，`HYC_PYTHON` 可指定解释器。构建产物仅写入 HYC。

来源与迁移前哈希见 [migration_manifest.csv](migration_manifest.csv)，当前检查见 [verification](verification/README.md)，历史版本和旧结果统一在 [archive](archive/README.md)。目录迁移日期：2026-11-27；统一归档日期：2026-12-02。
