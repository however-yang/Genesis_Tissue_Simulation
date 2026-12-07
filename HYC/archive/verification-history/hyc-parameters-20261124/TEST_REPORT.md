# HYC 参数集中整理验证

日期：2026-11-24（Asia/Shanghai）。只验证参数迁移、公开入口兼容和独立器械 CUDA 计算；未构建或替换老师的 LiverCudaSim.dll，也未运行组织仿真。

## Python

- 整理前已有 37 项测试通过。
- 整理后已有测试及 4 项迁移检查共 41 项通过。
- 覆盖旧导入指向同一类型/函数、旧 TOML 路径兼容、用户自定义同名文件不被重定向、本地组织几何默认值一致。
- 外部三维场景 `external_scene --help` 正常执行。
- `prepare_cuda_movecontrol` 使用新默认配置路径并生成 948 字节场景输入。

同一 kidney 配置、解析规则和 `grid_spacing_cm=0.6` 的参数包，整理前后完全一致：

```text
948 bytes
SHA256 eeb6886416ecab1138d1cce138da7ff404df41fe6273ba488156e30fca39b5cd
```

## CUDA

使用 CUDA 12.8、MSVC 和 `-arch=sm_120`，直接编译当前源码的独立 check/example，输出仅在本目录。

```text
GPU: NVIDIA GeForce RTX 5070 Laptop GPU (sm_120)
Teacher comparison: 16 cases x 16 GPU substeps, including guided motion and synthetic corrections, passed.
Instrument comparison: grasper + scissors, 120 GPU substeps, hierarchy, speed and actual jaw gap passed.
PASS: 29768 assertions
```

example 使用相同场景输入成功执行，夹爪开合刚度 150、剪刀开合刚度 2500。该检查包含合成修正，不代表真实组织接触或关节动力学已经接入。

参数定义与调用路径见 [parameters/README.md](../../endoscopic_tissue/senario_control/parameters/README.md)。历史 `hyc-cuda-20261124` 隔离源码与报告没有修改。

## 参数归属修正

按用户要求，将老师基础物理值、旧末端命令、剪刀场景预设、组织几何默认值及旧 DLL 固定提交值移出 HYC 参数目录。`parameters/settings.py` 仅保留 13 个 HYC 新增字段，兼容 Settings 在目录外引用它们。

修正后 43 项 Python 测试全部通过，包括参数归属边界检查；同一输入的 948 字节参数包 SHA256 仍与上面的基线一致。原生头文件没有因这次修正改变，无需重复编译。
