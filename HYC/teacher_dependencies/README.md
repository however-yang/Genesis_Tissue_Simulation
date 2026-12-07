# 老师依赖的本地副本

本目录属于 HYC 的运行依赖区，与 `senario_control/parameters` 的 HYC 数值配置分开。

- `endoscopic_tissue/native_backend.py`：老师的 Settings、Observation、Surface、NativeTissue 和 C ABI；默认旧 DLL 路径相对本副本。
- `endoscopic_tissue/grid.py`、`instrument_geometry.py`、`kidney.py`：组织网格、坐标转换、器械模型与组织几何。
- `endoscopic_tissue/scenario.py`：老师的场景预设与原动作参数。
- `endoscopic_tissue/rendering.py`、`visual_surface.py`、`assets/`：原有显示和资产，供旧显示测试入口使用。
- `endoscopic_tissue/native/bin-scissors/LiverCudaSim.dll`：旧组织适配路径所需的 DLL 副本；HYC 耦合入口使用 `HYCtissue/native/bin` 中的集成 DLL。
- `native/vendor/cuda/`：独立 HYC CUDA 运动测试实际引用的 XPBD、接触和夹持头文件及其 include 依赖。

复制源为项目根目录的 `endoscopic_tissue`，来源和原始 SHA256 已记录在 [迁移清单](../migration_manifest.csv)。老师原文件保留在原处；基础材料和场景参数保留原值。

HYC 通过 `HYC.teacher_dependencies.endoscopic_tissue` 导入本地副本。第三方 Genesis/CUDA/Python 环境仍由项目环境提供。
