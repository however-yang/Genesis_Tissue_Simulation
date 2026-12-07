# HYC 参数来源与运行流程

**这些 Draw.io/PNG 是 2026-11-24 的历史评估图。** 此后参数已统一，HYC CUDA 已接入独立组织 DLL，代码也已移入 HYC。当前调用链请看 [HYC 总说明](../README.md)；以下图示保留当时的未接入状态。

打开 [hyc-parameters-and-flows.drawio](hyc-parameters-and-flows.drawio)，在 Draw.io 页签中切换四张图。所有节点、文字和连线均可编辑。

| 页面 | 内容 | 预览 |
| --- | --- | --- |
| 01  参数来源与生效位置 | 当前代码有三类来源：TOML / 调用方输入、Python 默认值、原生适配层固定值。 | [PNG](previews/01-parameters.png) |
| 02  外部输入 → Python 运动 → 显示与记录 | 两种测试台复用同一 MotionBridge；组织物理、CUDA 关节计算与接触反馈尚未接入。 | [PNG](previews/02-python-motion.png) |
| 03  Python 关节目标 → 现有组织物理 → 实际反馈 | 当前关节控制路径：CPU 运动学驱动末端目标，原生求解器负责实际平移、间隙、组织接触与切割。 | [PNG](previews/03-tissue-physics.png) |
| 04  HYC CUDA 独立验证与未接通的位置 | 这里构建的是独立验证程序；没有替换或扩展现有组织 DLL。虚线只表示建议接入位置。 | [PNG](previews/04-hyc-cuda.png) |

图例：蓝色＝参数或配置来源；绿色＝Python 调用；橙色＝CUDA / 原生计算；灰色＝数据或输出；红色＝尚未接通或参数尚未统一。实线为现有关系，红色虚线为未实现的连接。

文件节点包含绝对路径、行号和 source_1 等自定义数据。可在 Draw.io 的“编辑数据”中查看；本地源文件链接能否直接打开取决于集成的设置。

核查日期：2026-11-24。图示反映当时源码，不代表本次迁移后的架构。

## 当时需要特别区分的状态

- 两个运动测试台只调用 MotionBridge，尚未绑定组织会话。
- MotionBridge.submit 只暂存；step 与 SimulationInterface.step_joints 都推进 CPU 关节，不能直接串联。
- 现有组织路径部分夹爪参数，以及剪刀 jawSpeed / jawMass / guided，仍在适配层写死。
- HYC CUDA 示例单独编译，不构建或替换组织 DLL；主求解器尚未调用 HYC。
- 关节控制角与原生实际铰点 / 间隙分开；完整关节受力需进一步动力学耦合。

## 源文件索引

所有路径相对于 C:/Simulation_Study；图中节点保存相应绝对路径。

参数已迁移到 [HYC 参数入口与调用路径](../senario_control/parameters/README.md)。已有 drawio/预览图保留整理前的记录，实际参数定义以新目录为准，旧 Python/CUDA 入口仅转发。

- [endoscopic_tissue/assets/instruments/davinci/meshes/classic/tool/gripper_cadiere_8mm.stl](C:/Simulation_Study/endoscopic_tissue/assets/instruments/davinci/meshes/classic/tool/gripper_cadiere_8mm.stl)
- [endoscopic_tissue/assets/instruments/dvrk_scissors/meshes/instruments/tip/179/tip_179_1.obj](C:/Simulation_Study/endoscopic_tissue/assets/instruments/dvrk_scissors/meshes/instruments/tip/179/tip_179_1.obj)
- [endoscopic_tissue/assets/instruments/dvrk_scissors/meshes/instruments/tip/179/tip_179_2.obj](C:/Simulation_Study/endoscopic_tissue/assets/instruments/dvrk_scissors/meshes/instruments/tip/179/tip_179_2.obj)
- [endoscopic_tissue/grid.py](C:/Simulation_Study/endoscopic_tissue/grid.py)
- [endoscopic_tissue/instrument_geometry.py](C:/Simulation_Study/endoscopic_tissue/instrument_geometry.py)
- [endoscopic_tissue/native/CMakeLists.txt](C:/Simulation_Study/endoscopic_tissue/native/CMakeLists.txt)
- [endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/config.cuh](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/config.cuh)
- [endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/joints.cuh](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/joints.cuh)
- [endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/scene_input.cuh](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/scene_input.cuh)
- [endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/state.cuh](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/state.cuh)
- [endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/tool_coupling.cuh](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/tool_coupling.cuh)
- [endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/translation.cuh](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/HYC_movecontrol/translation.cuh)
- [endoscopic_tissue/native/vendor/cuda/cut.cu](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/cut.cu)
- [endoscopic_tissue/native/vendor/cuda/cutting/pressure_blade.cuh](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/cutting/pressure_blade.cuh)
- [endoscopic_tissue/native/vendor/cuda/dc_recon.cu](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/dc_recon.cu)
- [endoscopic_tissue/native/vendor/cuda/grasp/tool_coupling.cuh](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/grasp/tool_coupling.cuh)
- [endoscopic_tissue/native/vendor/cuda/physics.cu](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/physics.cu)
- [endoscopic_tissue/native/vendor/cuda/xpbd/xpbd_solver.cu](C:/Simulation_Study/endoscopic_tissue/native/vendor/cuda/xpbd/xpbd_solver.cu)
- [endoscopic_tissue/native/vendor/src/plugin_api.cpp](C:/Simulation_Study/endoscopic_tissue/native/vendor/src/plugin_api.cpp)
- [endoscopic_tissue/native_backend.py](C:/Simulation_Study/endoscopic_tissue/native_backend.py)
- [endoscopic_tissue/rendering.py](C:/Simulation_Study/endoscopic_tissue/rendering.py)
- [endoscopic_tissue/scenario.py](C:/Simulation_Study/endoscopic_tissue/scenario.py)
- [HYC/senario_control/HYC_TEST/cuda_movecontrol/CMakeLists.txt](C:/Simulation_Study/HYC/senario_control/HYC_TEST/cuda_movecontrol/CMakeLists.txt)
- [HYC/senario_control/HYC_TEST/cuda_movecontrol/example.cu](C:/Simulation_Study/HYC/senario_control/HYC_TEST/cuda_movecontrol/example.cu)
- [HYC/senario_control/HYC_TEST/external_scene.py](C:/Simulation_Study/HYC/senario_control/HYC_TEST/external_scene.py)
- [HYC/senario_control/external_io/inputs/external_scene_inputs.json](C:/Simulation_Study/HYC/senario_control/external_io/inputs/external_scene_inputs.json)
- [HYC/senario_control/HYC_TEST/prepare_cuda_movecontrol.py](C:/Simulation_Study/HYC/senario_control/HYC_TEST/prepare_cuda_movecontrol.py)
- [HYC/senario_control/external_io/inputs/sample_inputs.json](C:/Simulation_Study/HYC/senario_control/external_io/inputs/sample_inputs.json)
- [HYC/senario_control/HYC_TEST/teacher_scene.py](C:/Simulation_Study/HYC/senario_control/HYC_TEST/teacher_scene.py)
- [HYC/senario_control/commands.py](C:/Simulation_Study/HYC/senario_control/commands.py)
- [HYC/senario_control/config.py](C:/Simulation_Study/HYC/senario_control/config.py)
- [HYC/senario_control/configs/kidney.toml](C:/Simulation_Study/HYC/senario_control/configs/kidney.toml)
- [HYC/senario_control/cuda_adapter.py](C:/Simulation_Study/HYC/senario_control/cuda_adapter.py)
- [HYC/senario_control/cutting.py](C:/Simulation_Study/HYC/senario_control/cutting.py)
- [HYC/senario_control/hyc_movecontrol_config.py](C:/Simulation_Study/HYC/senario_control/hyc_movecontrol_config.py)
- [HYC/senario_control/instrument_control/articulation.py](C:/Simulation_Study/HYC/senario_control/instrument_control/articulation.py)
- [HYC/senario_control/instrument_control/config.py](C:/Simulation_Study/HYC/senario_control/instrument_control/config.py)
- [HYC/senario_control/instrument_control/configs/instruments.toml](C:/Simulation_Study/HYC/senario_control/instrument_control/configs/instruments.toml)
- [HYC/senario_control/instrument_control/instruments.py](C:/Simulation_Study/HYC/senario_control/instrument_control/instruments.py)
- [HYC/senario_control/instrument_control/smoothing.py](C:/Simulation_Study/HYC/senario_control/instrument_control/smoothing.py)
- [HYC/senario_control/instrument_driver/motion_bridge.py](C:/Simulation_Study/HYC/senario_control/instrument_driver/motion_bridge.py)
- [HYC/senario_control/kidney.py](C:/Simulation_Study/HYC/senario_control/kidney.py)
- [HYC/senario_control/motion_feedback.py](C:/Simulation_Study/HYC/senario_control/motion_feedback.py)
- [HYC/senario_control/simulator.py](C:/Simulation_Study/HYC/senario_control/simulator.py)
