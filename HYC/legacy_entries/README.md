# 集中的兼容初始化与启动入口

整理日期：2026-12-04。工作区根目录原有的四个兼容文件夹已经移到这里：

```text
HYC/legacy_entries/
├── HYC_External_Driver/
├── HYC_Genesis_TEST/
├── HYC_Kidney_TEST/
├── HYCtissue/
├── __init__.py
└── relocation_manifest.csv
```

每个子目录的 `__init__.py`、`run.py` 和 `README.md` 共 12 个文件已集中。本目录存放兼容入口；实际驱动、测试和组织实现位于 `HYC/HYC_External_Driver`、`HYC/HYC_Genesis_TEST`、`HYC/HYC_Kidney_TEST` 和 `HYC/HYCtissue`。

`relocation_manifest.csv` 记录原路径、新路径和整理前后哈希。初始化转发文件保留原内容；启动脚本按新深度定位工作区，说明文件的相对链接也已更新。

## 推荐调用

从工作区根目录通过 HYC 的正式包名调用：

```cmd
cd /d C:\Simulation_Study
".venv\Scripts\python.exe" -B -m HYC.test_scenarios.interface_demo --case external-motion --scene wall-traction --autoplay
".venv\Scripts\python.exe" -B -m HYC.test_scenarios --case smoke --mode python --headless
```

直接调用 `input_motion` 与 `driver.step` 的命令仍使用 `from HYC.HYC_External_Driver import ...`。完整命令见 [运动播放检查](../docs/motion_playback_check.md)。

需要直接运行兼容脚本时，使用新文件路径，例如：

```cmd
".venv\Scripts\python.exe" -B HYC\legacy_entries\HYC_External_Driver\run.py --case smoke --mode python --headless
```

## 旧 Python 导入名

导入 HYC 时会注册本进程的兼容转发。因此先导入 HYC 后，`HYC_External_Driver`、`HYCtissue` 等旧导入名仍指向同一实现，不会加载第二份类或原生会话状态。`HYC.legacy_entries.HYC_External_Driver` 等集中后的包名也指向正式实现。

如果旧程序的第一条导入就是顶层 `HYC_External_Driver`，或者仍使用 `python -m HYC_External_Driver`，需在该 CMD 会话把集中目录加入 Python 搜索路径：

```cmd
cd /d C:\Simulation_Study
set "PYTHONPATH=C:\Simulation_Study\HYC\legacy_entries;%PYTHONPATH%"
".venv\Scripts\python.exe" -B -m HYC_External_Driver --case smoke --mode python --headless
```

程序不会修改系统环境变量或项目解释器配置。原根目录脚本的文件路径已经迁移，直接运行脚本时请使用新路径。

## 检查命令

```cmd
cd /d C:\Simulation_Study
".venv\Scripts\python.exe" -B -m unittest HYC.tests.test_layout HYC.tests.test_legacy_entries HYC.HYC_External_Driver.test_driver HYC.HYC_External_Driver.test_cli HYC.HYC_External_Driver.test_scenarios HYC.HYC_External_Driver.test_interface_demo HYC.HYC_External_Driver.test_viewer -v
```

2026-12-04 检查结果：30 项全部通过，用时 56.774 s。覆盖四个集中启动脚本、旧导入优先的独立进程、同一实现与类型身份、12 个文件的迁移哈希，以及现用运动输入和播放回归。
