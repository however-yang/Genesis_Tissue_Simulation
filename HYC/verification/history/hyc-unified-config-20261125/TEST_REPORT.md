# HYC 单文件配置验证

日期：2026-11-25（Asia/Shanghai）。HYC 数值统一到 `endoscopic_tissue/senario_control/parameters/config.toml`。老师原有基础设置仍在目录外，未修改或重建老师 DLL。

## 已验证

- 49 项 Python 测试全部通过。
- 外部运动、组织参数加载和 CUDA 打包使用同一文件与相同器械/设置快照。
- 单个 Pitch 限速修改同时影响两把器械的运动推进与 CUDA 关节参数；器械专属覆盖保持独立。
- HYC 设置修改进入组织适配器的原生初始化和剪刀命令，覆盖两种命令模式。
- 旧文件路径兼容、自定义同名文件、重新加载、未知关节和老师参数边界检查通过。
- 旧组织 DLL 不支持的开合速度倍率修改被明确拒绝，避免静默忽略。
- 外部场景的无窗口预览成功生成：`external_scene.png`。
- 实际 `native/bin-scissors/LiverCudaSim.dll` 在 294 节点小网格上完成初始化和一次物理步进，反馈有限且资源正常释放。该检查不代表完整组织接触/切割场景验证。

## CUDA 与默认值

使用现有独立 HYC CUDA 检查程序读取当前统一配置生成的 `scene-input.bin`：

```text
GPU: NVIDIA GeForce RTX 5070 Laptop GPU (sm_120)
Teacher comparison: 16 cases x 16 GPU substeps, including guided motion and synthetic corrections, passed.
Instrument comparison: grasper + scissors, 120 GPU substeps, hierarchy, speed and actual jaw gap passed.
PASS: 29768 assertions
```

同一默认配置及 `grid_spacing_cm=0.6` 的 948 字节参数包与合并前完全一致：

```text
SHA256 eeb6886416ecab1138d1cce138da7ff404df41fe6273ba488156e30fca39b5cd
```

默认构造器现在采用配置文件中的初始位姿/限速，原来依赖内置零位或固定一秒到达的两个测试改为显式设置初始状态和足够时长。没有改变关节计算公式。

配置说明与调用图见 [parameters/README.md](../../endoscopic_tissue/senario_control/parameters/README.md)。本次只统一参数来源及既有接口映射，没有把 HYC CUDA kernels 接入组织子步。
