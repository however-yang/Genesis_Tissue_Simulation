# HYC 输入整合实施记录

日期：2026-12-02。状态：统一输入核心与现有来源迁移完成。
依据：[输入整合 Runbook](/C:/Simulation_Study/HYC/docs/input_integration_runbook.md)。

## 已完成的接口与链路

统一入口：[input_motion(receiver, payload)](/C:/Simulation_Study/HYC/senario_control/instrument_driver/input.py:118)。
接受已创建的 MotionBridge、CoupledSession 或 ExternalMotionDriver，payload 可以是 Python Mapping 或严格 JSON 文本。
返回 InputReceipt，包含提交编号、接受字段和独立的规范化摘要；输入本身不改变器械状态或推进时间。

```python
from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion

def controller(frame):
    return {"grasper": {"pitch_deg": 10.0}, "is_cutting": False}

with ExternalMotionDriver(mode="coupled", scene="wall-traction") as driver:
    receipt = input_motion(driver, controller(driver.frame))
    frame = driver.step(include_surface=False)
```

`HYC.senario_control.instrument_driver`、`HYC.senario_control`、`HYC.HYC_External_Driver` 导出同一函数。
旧 submit(payload) 和 step(payload) 保持兼容；prepare(payload) 保留为无状态修改的预览。
同一耦合会话的外层驱动、CoupledSession 和内部 MotionBridge 共享一个 InputContext。

| 项目 | 实施结果 |
| --- | --- |
| 输入规范化 | 复用一个校验实现，关节范围来自配置；Mapping 路径不调用 JSON/文件 IO |
| JSON | 文本与文件使用相同严格规则，拒绝重复键、NaN/Infinity 和非法顶层 |
| 暂存/持续命令 | 全消息校验后原子合并；速度持续；绝对位姿取消对应速度；一次性目标成功后消费 |
| 空帧 | 没有新 payload 的 step 不再重新规范化待执行命令 |
| 回执/快照 | 规范化数据独立，pending_snapshot 只读；外部修改输入数组或回执不影响待执行命令 |
| 文件回放 | HYCtissue.input_sequence 改用共享全轨迹预检；后阶段非法时第一帧前拒绝 |
| stdin | 原始行交给统一输入，移除普通 json.loads 的单独入口 |
| 键盘/滑块/演示 | 原 submit 包装汇入统一入口；键盘累积和切割切换读取有效 pending |
| 生命周期 | 关闭与重置使旧上下文失效；纯运动场景重置也关闭旧输入句柄 |
| ABI/求解器 | HycCommand、DLL、CUDA 数学公式与配置未改动 |

## 事务与实际推进

输入函数只更新 pending，目标到实际状态的推进仍由执行端负责。
MotionBridge 在一帧开始保存 pending 与 Python 器械检查点；输入/积分失败或纯 Python 推进失败后恢复检查点。
CoupledSession 在原生步进开始前的输入/float32/提交失败可恢复 Python 与 pending，不改变用户帧。
一旦进入 LCS_Step，发生错误就停止并关闭会话，不宣称恢复了可能已经推进的组织。
若真实物理已经完成而表面读取失败，同样停止会话，禁止下一次 step 重放该帧。
待执行命令在成功构造接受帧后才确认消费；CUDA 子步数量保持原配置。

自动输入源回调注册、跨线程队列、类型化命令快捷通道和性能候选未启用。这些是 runbook 中的条件性后续方案；当前外部函数通过显式循环直接返回 Mapping 接入。

## 验证结果

重构前现有输入与 Python 驱动基线：43 项通过。
实施后覆盖 68 项不同测试，分组如下；各组已通过，没有将重复运行累计成测试数量。

| 分组 | 数量 | 主要覆盖 |
| --- | ---: | --- |
| 原有 external_io / MotionBridge / ExternalMotionDriver / CLI | 43 | 原运动、速度、位姿、回放、文件与 stdin 行为 |
| 新增 input_integration | 13 | 原子输入、只读 pending、零 JSON 字典直连、配置范围、暂停累积、关闭/重置、故障回滚及入口等价 |
| 真实 CoupledSession 与反馈渲染 | 7 | CUDA 独占推进、子步数、共享上下文、重置、原生故障、真实物理提交后表面故障、图像反馈 |
| 包布局与旧导入兼容 | 5 | 本地依赖、旧路径、导入转发、CUDA include 完整性 |

实际运行分组：原基线 43；第一次整合回归 55；GPU/反馈 7；最终新增重置与兼容分组 18（13 个输入整合 + 5 个布局检查）。
GPU 测试不保存截图，新增故障测试记录了真实提交后的原生子步计数，确认出错后不能继续重放。
未以本次测试声称全套长期夹持/剪切验收或输入性能提升；本次范围是输入重构及其单步/反馈回归。

重跑命令（VS Code CMD 终端）：

```cmd
cd /d C:\Simulation_Study
.venv\Scripts\python.exe -B -m unittest HYC.senario_control.HYC_TEST.test_input_integration HYC.senario_control.HYC_TEST.test_external_io HYC.senario_control.HYC_TEST.test_motion_bridge HYC.HYC_External_Driver.test_driver HYC.HYC_External_Driver.test_cli HYC.HYCtissue.test_coupling HYC.HYC_External_Driver.test_coupled_driver HYC.tests.test_layout -q
```

DLL SHA256 前后均为 `6cc2f6c1765d858c15bc3fcae6540b237dcd891ffac8eff601b7601266ce5591`。
配置 SHA256 前后均为 `70f0db8e54f5f8effd1ceb938112cf42c8b51494c7181003980cdaf6b5a59166`。
工作区还有独立的历史归档整理；本记录只描述输入链路变更，没有恢复或覆盖其他工作。
