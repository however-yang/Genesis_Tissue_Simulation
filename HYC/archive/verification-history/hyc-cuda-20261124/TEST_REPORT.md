# HYC CUDA 独立模块测试报告

核查日期：2026-11-24（Asia/Shanghai）。结果：**通过，29,768 项断言，检查程序与示例的退出码均为 0**。

## 环境和产物

- GPU：NVIDIA GeForce RTX 5070 Laptop GPU，sm_120。
- 驱动：581.29。
- CUDA 编译器：12.8.93；Visual Studio 2022 Developer Command Prompt 17.14.41。
- 本次将原生 vendor 源码和 HYC 检查 / 示例复制到 `source/`，从该副本重新编译；没有使用原目录中旧的 EXE 作为本次结果。
- 独立可执行文件：`bin/hyc_movecontrol_check.exe`、`bin/hyc_movecontrol_example.exe`。
- 当前场景输入由现有 Python 参数打包器重新生成：`inputs/scene-input.bin`，948 字节。
- 配置：`C:/Simulation_Study/endoscopic_tissue/senario_control/configs/kidney.toml`。参数解析和模型资产读取使用原项目的 Python 环境；本报告的源码隔离针对编译使用的原生 / CUDA 文件。
- 41 个复制后的源文件与原项目文件的 SHA256 一致，见 [源码清单](logs/source-manifest.csv)。参数包、EXE 与 TOML 的哈希见 [产物哈希](logs/artifact-hashes.csv)。

## 已执行的检查

| 检查 | 方法 | 结果 |
| --- | --- | --- |
| 关节与部件层级 | 对两种器械各取 128 个姿态，使用独立双精度 4×4 矩阵参考比较父子变换；包含非单位关节轴与斜向铰点偏移 | 通过 |
| 开合几何 | 比较两瓣尖端距离与计算间隙 | 通过 |
| 参数与输入异常 | 越界目标、零四元数、零 / 溢出时间步、不支持的开合轴、零质量；检查非法输入不留下部分更新 | 通过 |
| 与原生预测公式的 GPU 对照 | 编译真实的原生 `grasp/tool_coupling.cuh`，与 HYC 一同在 GPU 执行；16 组参数 × 16 子步，包含导向、预载保持、合成位移 / 间隙修正与速度回写 | 通过 |
| 接触代理帮助函数 | 对杆体、双刃、刀背与腕部代理，与原生帮助函数比较；这是几何公式检查，不是真实组织接触测试 | 通过 |
| GPU 场景参数传输 | 检查设备端配置转换保留底座、开合刚度与移动上限 | 通过 |
| 两把器械的 GPU 更新 | 120 个子步，每步 1/120 秒；检查关节限速、目标到达、实际部件变换与实际铰点 / 间隙同步 | 通过 |
| 单器械错误隔离 | 一把器械提交越界命令，检查该器械状态不被修改，另一把返回正常状态码 | 通过 |
| 独立场景示例 | 使用当前配置初始目标，按场景 dt / substeps 执行一帧并回读状态 | 通过 |

检查程序原始输出见 [check.log](logs/check.log)，编译日志见 [build.log](logs/build.log)。

```text
GPU: NVIDIA GeForce RTX 5070 Laptop GPU (sm_120)
Teacher comparison: 16 cases x 16 GPU substeps, including guided motion and synthetic corrections, passed.
Instrument comparison: grasper + scissors, 120 GPU substeps, hierarchy, speed and actual jaw gap passed.
PASS: 29768 assertions
```

## 场景示例输出

示例保持配置中的初始控制角，不代表已经执行接触动作。完整输出见 [example.log](logs/example.log)。

| 器械 | Roll / Pitch / Yaw | 实际间隙（cm） | 实际铰点（cm） | 开合刚度 |
| --- | --- | --- | --- | --- |
| 夹爪 | 0 / 0 / 0 | 0.691120 | (-2.3740, 7.3820, 0.0000) | 150 |
| 剪刀 | 0 / 0 / 0 | 1.677672 | (0.6656, 3.6968, 2.2703) | 2500 |

## 本次结果的范围

本次验证 HYC 已有 CUDA 独立模块、原生预测公式对照、参数传输与器械状态同步。合成接触修正仅用于检查更新公式；没有创建真实组织求解会话，没有执行组织阻挡、夹持、切割、拓扑更新或组织会话重置测试。

独立双精度矩阵参考用于检验层级运动学；本次没有逐步回放 Python MotionBridge 并与完整 CUDA 轨迹逐帧对照。主组织求解器的 HYC 子步接入仍需另行实现和验证。

## 重跑

在 CMD 中直接运行（使用本次已生成的参数包）：

```bat
C:\Simulation_Study\isolated_tests\hyc-cuda-20261124\run_tests.cmd
```

若修改隔离源码，可先运行 [build_hyc.cmd](build_hyc.cmd)，再运行 [run_tests.cmd](run_tests.cmd)。原项目源码的修改不会自动覆盖本次保存的源码副本。

重新生成当前场景输入：

```bat
cd /d C:\Simulation_Study
uv run --no-sync python -B -m endoscopic_tissue.senario_control.HYC_TEST.prepare_cuda_movecontrol --output "C:\Simulation_Study\isolated_tests\hyc-cuda-20261124\inputs\scene-input.bin"
```
