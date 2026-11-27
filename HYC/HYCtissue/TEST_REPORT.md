# HYC 与组织耦合验证报告

日期：2026-11-25（Asia/Shanghai）。GPU：NVIDIA GeForce RTX 5070 Laptop GPU，sm_120。CUDA：12.8；VS 2022。使用本目录新编译的 `native/bin/LiverCudaSim.dll`，没有用旧组织 DLL 代替集成结果。

## 已通过的验证

| 检查 | 结果 | 记录 |
| --- | --- | --- |
| 原生独立集成构建 | 新增 HYC ABI 与组织求解器编译成功 | [build.log](results/build.log) |
| 三帧联合烟雾测试 | 3 用户帧；初始化 3 子步 + 运行 9 子步，原始计数 12 | [smoke.log](results/smoke.log) |
| 真实 GPU 耦合接口 | 3 项测试通过：CPU advance 被禁止仍可运行；恰好 N 子步；GPU FK 与 CPU 矩阵参考一致；非法输入保留已暂存命令；实际间隙/铰点与组织反馈一致；重置与释放 | [coupling-tests.log](results/coupling-tests.log) |
| 纯运动回归 | 原有 26 项 MotionBridge 测试通过，无断言削弱 | [motion-regression.log](results/motion-regression.log) |
| 切割许可关闭对照 | 300 帧，903 个原始子步；两刃均产生组织载荷；126 帧有载荷且实际间隙大于控制间隙；断裂数 0 | [contact-validation.log](results/contact-validation.log) |
| 切割许可开启的完整 wall 序列 | 1,185 帧，3,558 个原始子步；完成三轮剪切、牵拉、退刀与后续步进；断裂数 3，最多 75 个夹持点 | [results.json](results/contact-validation/results.json) |
| 切割后的生命周期 | 两组对照结束后均可重置整个组织/HYC 会话，断裂状态清零；再次单步计数正确；关闭后 active_session=False | [contact-validation.log](results/contact-validation.log) |
| 实际 Genesis 显示 | 500 帧时读取求解后的组织表面和 HYC 实际部件变换，保存图像并完成可视检查 | [wall-coupled.png](results/wall-coupled.png) |
| kidney 初始化与显示 | 完成 6 用户帧，原始子步计数为 21；组织、肾脏外形与实际器械图像可正常生成，已检查截图 | [kidney-coupled.png](results/kidney-coupled.png) |

## 实际组织响应

切割许可关闭时，左右刃最大载荷分别为 4.086 / 4.196 N；受载帧最大“实际间隙－控制间隙”为 0.13768 cm，断裂数为 0。

完整切割序列中，左右刃最大载荷分别为 6.552 / 8.993 N；受载帧最大间隙差为 0.22752 cm，453 帧满足受载且实际间隙受组织阻挡。最终表面有 15,268 个三角形。完整轨迹与指标位于 `results/contact-validation/`。

这些指标证明实际组织响应和切割许可进入了联合流程，不将它们解释为动力学参数已完成实验标定或渲染网格与接触代理逐面等同。

## 实现归属与限制

- HYC 在 `xpbd_substep()` 中推进关节和 FK，设备端目标直接交给原有工具预测。
- `d_coupledTool` 和 `d_bladeBody` 是唯一的实际工具状态，在统一组织迭代中持续修正；完整部件在帧末依据实际铰点、间隙与控制构型重建。
- Python 只消费一次外部帧输入；没有同时执行 MotionBridge.step / SimulationInterface.step_joints 的双重关节推进。
- 原生层每子步仍回读少量目标/接受状态，以复用现有夹持切换和剪刀元数据；子步之间不向 Python 传输。性能尚未专项优化。
- 腕部旋转方向仍为指定运动学；本次没有增加关节力矩、惯性或组织阻力对 Roll/Pitch/Yaw 的动力学耦合。
- 当前使用原有平移/开合预测，而非替换为独立示例的整套 HYC CoupledTool 预测。
- 本次较长完整接触序列作为独立验证运行，不加入常规 CI 的短测试预算。

## 重跑

```bat
C:\Simulation_Study\HYCtissue\build_native.cmd
cd /d C:\Simulation_Study
uv run --no-sync python -B -m unittest HYCtissue.test_coupling -v
uv run --no-sync python -B -m HYCtissue.validate_contact
C:\Simulation_Study\HYCtissue\run_coupled.cmd --scene wall --demo
```
