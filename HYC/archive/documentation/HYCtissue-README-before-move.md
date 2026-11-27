# HYCtissue：HYC CUDA、组织物理与 Genesis 显示耦合

这里已将 HYC CUDA 关节运动学接入组织物理子步，并使用老师的 Genesis 渲染显示实际器械状态和变形、切割后的组织。渲染副本和原有参数来源继续保留。

## 启动（CMD）

首次或修改原生源码后，编译本目录的独立 DLL：

```bat
C:\Simulation_Study\HYCtissue\build_native.cmd
```

手动控制，默认从 wall 场景初始位姿开始并暂停：

```bat
C:\Simulation_Study\HYCtissue\run_coupled.cmd
```

运行完整 wall 预设动作；动作经过 HYC CUDA，组织求解使用现有接触、夹持和切割流程：

```bat
C:\Simulation_Study\HYCtissue\run_coupled.cmd --scene wall --demo
```

kidney 场景及无需交互的短运行 / 截图：

```bat
C:\Simulation_Study\HYCtissue\run_coupled.cmd --scene kidney --demo
C:\Simulation_Study\HYCtissue\run_coupled.cmd --scene wall --demo --headless --steps 500 --snapshot C:\Simulation_Study\HYCtissue\results\wall-coupled.png
```

手动模式：`1/2` 选择器械，`SPACE` 运行/暂停，`N` 单步，`R` 重置整个会话，`ESC` 退出。`W/A/S/D` 调整底座 XY，`[/]` 调整 Z；`J/L` 为 Roll，`I/K` 为 Pitch，`U/O` 为 Yaw；`Z/X` 闭合/张开；`C` 切换剪切许可。暂停时可以暂存目标，单步或运行时才应用。

`--input` 可以读取外部 JSON；其 `dt_s` 必须与组织会话 `settings.dt` 相同。`--config` 可指定统一参数文件。轨迹与最终摘要默认保存到 `HYCtissue/results`；`--output` 可指定其他目录。

## 实际耦合链路

```text
外部输入 / JSON / 手动控制
  → MotionBridge.apply_inputs：校验、底座命令与关节目标（不推进 CPU 关节）
  → LCS_HYC_Submit：一次提交两把器械的运行时目标
  → physics_step：统一帧 dt 与子步循环
      → HYC advanceJoint → forwardKinematics → toolPose
      → 原有平移 / 开合预测，直接读取设备端目标
      → 原有统一组织求解器：接触、夹持、材料变形
      → 双刃载荷、实际扫掠、切割、拓扑与表面重绑定
  → Finalize / 接触细化后读取最终实际状态与组织表面
  → CoupledView：实际部件变换 + 组织 Genesis 显示
```

关节控制角由 HYC 在每个物理子步推进；实际位置、间隙、速度和有效逆质量仍由原生 `d_coupledTool` / `d_bladeBody` 持有并参与组织迭代。没有将独立 HYC `CoupledTool` 指针强转给组织求解器，也没有在帧末复制一个修正量代替耦合。

为保留现有原生夹持切换、剪刀元数据和 CUDA Graph 失效规则，每个子步有一次小规模的原生元数据回读；预测直接读取设备目标，子步之间不回到 Python。它是当前实现的性能成本，后续可继续优化。

## 新增实现文件

| 文件 | 职责 |
| --- | --- |
| `coupling.py` | `CoupledSession`、DLL ABI、输入提交、最终控制/实际状态、组织反馈与重置 |
| `coupled_view.py` | 保留组织渲染，按 HYC 实际部件变换放置腕部、杆体和两瓣 |
| `run.py` / `run_coupled.cmd` | 手动窗口、预设演示、JSON、轨迹与截图入口 |
| `native/vendor/cuda/hyc_api.h` | 初始化、目标提交、状态回读的纯 C 传输结构 |
| `native/vendor/cuda/hyc_integration.cuh` | GPU 关节推进、正运动学、目标与原生实际工具连接、部件反馈 |
| `native/vendor/cuda/xpbd/xpbd_solver.cu` | 独立副本中的每子步 HYC 接入与原有组织迭代 |
| `native/vendor/cuda/grasp/tool_coupling.cuh` | 独立副本中将原预测公式提取为设备函数，供两种入口共用 |
| `native/vendor/src/plugin_api.cpp` | 新增 HYC 初始化、提交、回读、版本与结构大小导出 |
| `build_native.cmd` | 构建 `HYCtissue/native/bin/LiverCudaSim.dll` |
| `test_coupling.py` / `validate_contact.py` | 真实 GPU 的接口与完整组织接触、切割、重置验证 |

原有组织原生源码和 DLL 保留在 `endoscopic_tissue/native`。本次在原 Python `MotionBridge` 新增输入消费方法，原 `step()` 复用该方法再推进 CPU 关节，纯运动接口继续可用。

## 验证与当前能力

详细记录见 [TEST_REPORT.md](TEST_REPORT.md)。三项真实 GPU 耦合接口测试、原有 26 项纯运动测试通过；wall 完整 1,185 帧得到 3 次断裂与最多 75 个夹持点；关闭切割许可运行 300 帧，断裂数为 0。切割后重置、再次步进和资源释放通过。

```bat
cd /d C:\Simulation_Study
uv run --no-sync python -B -m unittest HYCtissue.test_coupling -v
uv run --no-sync python -B -m HYCtissue.validate_contact
```

当前耦合是“指定关节运动学驱动器械与组织交互”。组织能修正实际平移和开合；Roll/Pitch/Yaw 没有关节惯性、驱动力矩和接触力矩耦合。原有剪刀腕部接触仍使用胶囊代理，显示使用分段网格。

旧组织预测的开合速度倍率为 4；当前集成明确拒绝其他倍率，避免参数被忽略。统一接触模式须为 1 或 2。初始化会执行一个组织帧，原始 native_substeps 包含初始化；用户帧从 step=0、time_s=0 开始。

HYC 唯一数值配置在 [parameters/config.toml](../endoscopic_tissue/senario_control/parameters/config.toml)。本目录新增 `load_parameters()` 读取同一配置；原有组织几何和老师 Settings 类型继续保留在目录外，不复制进 HYC 参数文件。

## 已复制的文件

以下文件最初逐字节复制自 `C:/Simulation_Study/endoscopic_tissue`。`grid.py` 和 `kidney.py` 的原有默认值继续保留在本目录，渲染和坐标计算逻辑保持原样：

| 文件 | 职责 |
| --- | --- |
| `rendering.py` | `EndoscopicView`：Genesis 场景、组织材质、背景、器械显示、表面更新、内窥镜效果、截图与释放 |
| `instrument_geometry.py` | 加载器械网格，计算夹爪、刀刃、刀背和腕部几何 |
| `grid.py` | 原生厘米坐标与 Genesis 米坐标转换，以及组织网格相关工具 |
| `kidney.py` | 肾脏与肿瘤外形、组织着色使用的空间信息 |
| `visual_surface.py` | 显示用表面细分，保持裂口分离，不修改物理拓扑 |
| `assets/` | 本地组织贴图、夹爪、剪刀和腕部模型及原来源说明 |

初始复制清单与 SHA256 位于 [copy_manifest.csv](copy_manifest.csv)。其中包含 5 个代码文件和 28 个资产 / 来源说明文件；它记录初始副本，不代表参数整理后的当前文件哈希。

## 当前保留的共享依赖

- Genesis 引擎继续使用当前项目安装的 `genesis`，没有另复制一套引擎。
- 本目录 `native_backend.py` 继续转出老师的 `Settings`、`Observation`、`Surface` 数据记录。
- 导入不会创建 `NativeTissue` 实例或加载组织 DLL。
- 组织与 HYC 会话由新增 `coupling.py` 创建，加载本目录独立构建的集成 DLL；渲染数据类型继续复用老师定义。

## 渲染入口

在 `C:/Simulation_Study` 的项目 Python 环境中导入：

```python
from HYCtissue.rendering import EndoscopicView
from HYCtissue.native_backend import Observation, Settings, Surface, load_parameters
from endoscopic_tissue.senario_control.parameters.scene import resolve_settings

config = load_parameters()
settings = resolve_settings(config)
```

渲染接收求解器提供的实际反馈和组织表面：

```python
view = EndoscopicView(settings, supersample=1)
try:
    view.update(surface, observation)
    image_bgr, depth = view.render()
finally:
    view.close()
```

这里的 `settings`、`surface`、`observation` 应由调用方提供。`EndoscopicView` 更新显示；HYC 与组织物理的步进应由外部会话负责。

联合会话中请使用 `CoupledView.update_frame(frame)`；它在保留上述组织显示逻辑的同时，读取帧末实际器械部件变换。

复制日期：2026-11-24（Asia/Shanghai）。

耦合实现与验证日期：2026-11-25（Asia/Shanghai）。
