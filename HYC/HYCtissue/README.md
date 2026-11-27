# HYC CUDA、组织物理与 Genesis 显示

本目录是独立的 HYC/组织耦合实现，现已集中在 [HYC 总目录](../README.md)。老师原有组织源码和 DLL 留在项目根目录的 endoscopic_tissue；所需 Python 类型、几何与场景读取 [teacher_dependencies](../teacher_dependencies/README.md) 中的副本。

## 启动

在 C:/Simulation_Study 下使用项目解释器：

```powershell
# 手动控制，默认 wall 场景，初始暂停
& '.\.venv\Scripts\python.exe' -B -m HYC.HYCtissue.run

# 预设动作
& '.\.venv\Scripts\python.exe' -B -m HYC.HYCtissue.run --scene wall --demo

# 无窗口，限制帧数
& '.\.venv\Scripts\python.exe' -B -m HYC.HYCtissue.run --scene kidney --demo --headless --steps 3 --output HYC/HYCtissue/results/check
```

手动模式：1/2 选择器械，空格运行/暂停，N 单步，R 重置，Esc 退出。W/A/S/D 调整底座 XY，[/] 调整 Z，J/L 为 Roll，I/K 为 Pitch，U/O 为 Yaw，Z/X 开合，C 切割许可。暂停时暂存目标，单步或运行时应用。

`--input` 读取 JSON 轨迹，输入步长须匹配组织 settings.dt；`--config` 指定统一参数文件。默认结果在本目录 results/，`--output` 可指定其他目录。

## 实际调用链与接口

```text
外部字典 / JSON / 手动控制
  → MotionBridge.apply_inputs：消费输入，不推进 CPU 关节
  → CoupledSession → LCS_HYC_Submit：提交两把器械目标
  → physics_step 的物理子步
      → HYC advanceJoint / forwardKinematics / toolPose
      → 原生工具平移与开合预测，读取设备目标
      → 组织接触、夹持、材料变形
      → 剪刀载荷、实际扫掠、切割、拓扑与表面更新
  → 最终实际器械状态 / Observation / Surface
  → CoupledView / Genesis 显示 / JSONL 反馈
```

| 文件 | 职责 |
| --- | --- |
| coupling.py | CoupledSession、DLL ABI、输入提交、实际状态与组织反馈、重置和释放 |
| coupled_view.py | 组织显示与实际腕部、杆体、两瓣变换 |
| run.py | 手动窗口、预设动作、JSON 轨迹和结果入口 |
| native/vendor/cuda/hyc_api.h | 初始化、提交和回读的 C 传输结构 |
| native/vendor/cuda/hyc_integration.cuh | GPU 关节推进、运动学目标、原生实际工具连接及部件反馈 |
| native/vendor/cuda/xpbd/xpbd_solver.cu | 每个物理子步的 HYC 接入和组织迭代 |
| native/vendor/src/plugin_api.cpp | HYC 初始化、提交、回读、版本及结构大小导出 |
| native/bin/LiverCudaSim.dll | 集成 DLL，迁移保留原二进制内容 |
| test_coupling.py / validate_contact.py | 真实 GPU 接口、接触、切割及重置验证 |

## 参数与物理边界

唯一 HYC 数值配置在 [parameters/config.toml](../senario_control/parameters/config.toml)。load_parameters()、外部运动和 CUDA 参数打包读取同一文件。老师基础 Settings、组织几何与场景预设保留在依赖副本中，不混入 HYC 参数文件。

关节控制角由 HYC 每个物理子步推进。实际平移、间隙、速度和有效逆质量由原生工具状态持有并参与组织迭代；组织可以修正平移和开合。Roll/Pitch/Yaw 仍为指定运动学驱动，未求解关节惯性、驱动力矩和接触力矩。剪刀腕部接触使用胶囊代理，显示使用分段网格。

当前开合速度倍率须为 4，统一接触模式须为 1 或 2。初始化执行一个组织帧；native_substeps 包含初始化，用户帧从 step=0、time_s=0 开始。每子步仍有一次小规模原生元数据回读，预测直接读取设备目标。

## 依赖与构建

本目录保留原有 rendering.py、instrument_geometry.py、grid.py、kidney.py、visual_surface.py 及资产副本。native_backend.py 现在转出 HYC.teacher_dependencies.endoscopic_tissue.native_backend 的类型。

Genesis 使用当前项目环境。导入不创建组织会话；CoupledSession 创建会话并加载本目录 DLL。重新编译见 [构建说明](../README.md)。旧缓存在 ../archive/native-build-before-move/，新构建使用 native/build/。

```python
from HYC.HYCtissue.coupling import CoupledSession

with CoupledSession('wall') as session:
    frame = session.step({'grasper': {'pitch_deg': 10}, 'is_cutting': False})
    print(frame.observation.grip_points)
```

历史耦合验证见 [TEST_REPORT.md](TEST_REPORT.md)，最初资产复制记录见 [copy_manifest.csv](copy_manifest.csv)。本次迁移见 [migration_manifest.csv](../migration_manifest.csv)，旧说明保存在 [archive](../archive/documentation/HYCtissue-README-before-move.md)。本次仅整理目录、导入和构建路径，保留已有耦合算法。
