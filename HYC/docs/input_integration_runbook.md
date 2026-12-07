# HYC 输入整合为一个函数 Runbook

日期：2026-12-02。状态：统一输入核心、共享上下文及现有来源迁移已实现；自动回调注册和跨线程队列仍为按需后续功能。
老师要求：将输入部分整合为一个函数。范围：HYC 的一条运动指令从外部来源到待执行命令的入口。
关联：[惯性、力矩与拉格朗日乘子 Runbook](/C:/Simulation_Study/HYC/docs/lagrange_multiplier_runbook.md)。输入重构先独立验收，不同时修改物理求解公式。

## 1. 交付目标

提供一个可直接调用的公共函数：

```python
input_motion(receiver, payload) -> InputReceipt
```

receiver 是已创建的 ExternalMotionDriver、CoupledSession 或 MotionBridge；它们通过统一接口暴露同一个会话的 InputContext。
payload 优先为外部函数直接返回的一条运动指令 Mapping；以后如增加类型化命令，使用同一个输入入口。
JSON 文本仅为可选来源适配，不作为函数之间的必经媒介。Mapping 路径不调用 json.dumps/json.loads、不写文件、不启动子进程。
函数统一执行必要的来源适配、字段与范围校验、四元数归一化、持续命令合并和原子暂存，返回提交回执。

同一调用可以同时输入夹爪、剪刀与切割许可。每个调用只暂存，不推进时间、不调用关节 advance、不执行组织求解、不改变实际角或实际位姿。
step 保留为明确的推进函数；这使暂停输入、连续键盘操作和 CUDA 独占实际关节推进都有确定语义。
“一个函数”指一个公共运动输入入口和一套命令规则。内部可有解析、校验、合并辅助函数，旧 submit 只作兼容转发。

配置加载/会话创建、JSON 文件读取、轨迹调度和输出记录按原职责保留；它们产生的每条运动命令都进入 input_motion。
函数不根据字符串内容猜测文件名，不在一次输入调用中自动播放整条轨迹。
外部函数直接接入的评估、现有可调用示例、可选回调和性能测量见第 9 节。

## 2. 重构前问题与迁移要求

| 位置 | 当前职责/问题 | 整合要求 |
| --- | --- | --- |
| [motion_input.py](/C:/Simulation_Study/HYC/senario_control/external_io/motion_input.py) | 有统一 Mapping 校验与四元数归一化；关节范围可选绑定实例 | 复用校验规则，正式输入始终按会话配置检查范围 |
| [motion_bridge.py](/C:/Simulation_Study/HYC/senario_control/instrument_driver/motion_bridge.py) | prepare 合并、submit 暂存、apply_inputs 又 prepare；持有 _commands/_cutting | 抽取一个 InputContext；无新输入的 step 不再规范化空 Mapping |
| [driver.py](/C:/Simulation_Study/HYC/HYC_External_Driver/driver.py) | 按 Python/coupled 路由 submit 和带 payload 的 step | 路由只决定执行后端；输入规则只保留一份 |
| [coupling.py](/C:/Simulation_Study/HYC/HYCtissue/coupling.py) | 消费输入、构造 HycCommand、回滚直接访问私有命令 | 使用统一上下文的事务快照与消费接口；ABI 打包保留独立职责 |
| [sequence.py](/C:/Simulation_Study/HYC/senario_control/external_io/sequence.py) | 整条文件预检；先校验后播放 | 保留预检，播放每阶段经统一函数暂存 |
| [HYCtissue/run.py](/C:/Simulation_Study/HYC/HYCtissue/run.py) | input_sequence 自行 json.loads、局部检查；manual_input 读取 _commands | 统一严格加载/轨迹校验；键盘读取公开的待执行快照 |
| [cli.py](/C:/Simulation_Study/HYC/HYC_External_Driver/cli.py) | stdin 使用普通 json.loads | 原始 JSON 文本交给统一输入解析，保留重复键/非有限数检查 |
| [json_io.py](/C:/Simulation_Study/HYC/senario_control/external_io/json_io.py) | 文件读取已拒绝重复键和 NaN/Infinity，支持 BOM | 文本解析与文件解析复用同一套严格 JSON 规则 |

当前 ExternalMotionDriver 已有 submit/step 封装，但仅多加一个外层函数而不迁移上述规则，不能完成输入整合。
这里的重复输入处理不是重复物理求解，应分别诊断。

## 3. 公共函数约定

实现：[instrument_driver/input.py](/C:/Simulation_Study/HYC/senario_control/instrument_driver/input.py)。
公共导出：`HYC.senario_control.instrument_driver.input_motion`，以及 `HYC.senario_control` / `HYC.HYC_External_Driver` 中同一函数的便捷导出。

以下统一输入 API 已实现：

```python
from HYC.HYC_External_Driver import ExternalMotionDriver
from HYC.senario_control.instrument_driver import input_motion

with ExternalMotionDriver(mode="coupled", scene="wall-traction") as driver:
    receipt = input_motion(driver, {
        "grasper": {"pitch_deg": 10.0, "opening_deg": 15.0},
        "scissors": {"linear_velocity_cm_s": [0.0, 0.0, 0.1]},
        "is_cutting": False,
    })
    # 此时仅暂存，step 和 native_substeps 未改变。
    frame = driver.step(include_surface=False)
```

stdin 同样使用 `input_motion(driver, line)`，之后由原有调度显式 step。
文件回放仍先 load_sequence(path)，再逐阶段 input_motion(receiver, stage["input"])，按 steps 调度。
键盘和老师 endpoint_payload 只生成同格式的指令，不自行修改器械或上传 DLL。

### 3.1 输入字段与单位

| 层级 | 接受字段 | 单位/语义 |
| --- | --- | --- |
| 顶层 | grasper、scissors | 两把器械各自的部分更新 Mapping |
| 顶层 | is_cutting | bool；切割许可，不代表已经发生断裂 |
| 器械 | base_position_cm | 三维世界位置目标，cm |
| 器械 | base_quaternion_xyzw | 非零四元数，归一化后暂存 |
| 器械 | linear_velocity_cm_s | 三维世界线速度，cm/s；持续命令 |
| 器械 | angular_velocity_deg_s | 三维世界底座角速度，deg/s；不是腕部关节速度 |
| 器械 | roll_deg、pitch_deg、yaw_deg、opening_deg | 关节目标角，deg；范围来自配置 |

payload 不接受 dt_s、time_s、step、mode、scene、实际状态、惯量或乘子；时间/模式/参数由会话持有。
后续若新增关节力矩控制，应另定义明确的控制模式与协议，不能把实际力矩反馈混入现有角度输入。

### 3.2 合并与持续规则

1. 未提供的器械/字段保留已有命令状态；空 Mapping 是合法无变更输入。
2. 多次合法输入按调用顺序逐字段合并；同字段最后一次合法提交生效。
3. 同一条消息中，位置与线速度互斥，底座四元数与底座角速度互斥。
4. 后提交绝对位置取消对应持续线速度；后提交四元数取消持续底座角速度。反向提交速度取消待执行的对应绝对位姿。
5. 速度持续到被替换、显式置零或会话重置。绝对位姿消费一次；关节目标应用后由执行端保持。
6. is_cutting 未提供时保留状态；暂存期间的键盘切换应基于待执行值，不只读取上一帧实际开关。
7. 不给未提供字段补零，不自动播放老师动作，不把输入数组保存为外部可变引用。
8. 两把器械和切割许可先全部检查，再一次提交；某字段非法时整条消息失败，保留此前合法待执行输入。

### 3.3 结果与错误

InputReceipt 包含会话内提交编号、接受字段和独立的规范化输入摘要；不声称实际运动已完成。
输入回执不含物理 step/time_s 的新增值。外部修改回执或原始 payload 不能改变待执行输入。
格式/范围/数值错误用 ValueError，已关闭/失效上下文用 RuntimeError；错误保留字段路径，便于定位。
不自动限幅普通 API 的非法角度。键盘增量可按配置边界生成合法目标，输入函数仍严格校验。
JSON 文本拒绝重复键、NaN/Infinity、非 Mapping 顶层和未知字段；UTF-8 BOM 规则与文件一致。
Path 或轨迹 stages 不是单条 payload，给出明确错误，引导调用已有文件加载与调度。

## 4. 状态所有者与消费事务

### 4.1 每个会话只有一个 InputContext

InputContext 持有配置快照/范围、两把器械的待执行字段、持续速度、切割许可、提交编号和生命周期标识。
ExternalMotionDriver、内部 CoupledSession 和 MotionBridge 访问同一对象；不各维护一份 pending。
纯 Python 驱动使用自己的会话上下文。上下文无全局单例，不创建器械、不加载 DLL、不保存仿真时钟。
reset 创建/重置会话上下文，清除持续速度和旧切割指令；旧句柄失效。外层驱动动态访问当前上下文，避免缓存已失效对象。

供键盘读取的 pending_snapshot 是独立只读数据。滚动增量和切割切换读取有效待执行值。
事务快照、消费标识和回滚由上下文接口负责，窗口与 coupling.py 不再访问 _commands/_cutting。

### 4.2 输入函数只有一次原子提交

实现结构如下；解析、无副作用合并和提交封装在 InputContext 内：

```python
def input_motion(receiver, payload):
    context = receiver.input_context
    context.require_open()
    return context._submit(payload)  # Mapping 直接走对象路径；仅 JSON 文本执行解析
```

所有校验/合并完成前不修改上下文。公共函数不调用 receiver.submit，以免兼容包装递归回到自己。
规范化优先依据配置而非实际关节坐标，使未来 q_actual 和 q_target 分开后仍适用。
一次实时原始输入在提交时规范化；step(None) 不重新解析待执行消息。
文件预检和实际提交可以复用同一个纯校验函数分别检查；预检必须无状态修改，不能调用会提交的 input_motion。
不为减少一次校验而提供让外部绕过检查的 normalized=True 参数。

### 4.3 step 的责任

1. 对 step(payload) 兼容调用，在暂存新 payload 前保存输入/目标状态快照，再调用 input_motion。
2. 从统一上下文读取 pending 与持续速度，用会话 dt_s 一次生成本帧底座目标；世界角速度仍按左乘旋转积分。
3. 两把器械的派生位姿、目标、数值溢出及原生 float32 表示检查通过后再提交执行。
4. Python 模式只推进一次 Python 关节；coupled 模式只提交目标，实际关节由 CUDA 子步推进。
5. 成功后确认消费一次性命令，保留持续速度；同步实际反馈，更新用户帧和时钟一次。

输入函数本身不完成第 2～5 项。HycCommand 打包是传输适配，不是另一个外部输入入口，不执行 FK 或实际关节推进。
未来惯性/力矩模式中输入只改 q_target，不改 q_actual/qdot_actual；单位转换在明确的动力学/ABI 边界执行。

### 4.4 失败边界

- 非法新输入：保留之前 pending、目标、实际状态、帧和时间。
- 底座积分溢出或 float32 无法表示：在实际推进前失败，恢复带 payload 的 step 开始前的待执行状态。
- 直接 input_motion 暂存后调用 step 失败：若物理尚未推进，保留那次合法暂存，供用户改正或重试。
- 原生子步已经部分执行后发生错误：停止/关闭会话并保存失败信息，不宣称恢复了物理状态；不自动重放命令。
- 已成功推进后反馈/表面读取失败：按物理已提交处理或停止会话，不能仅回滚输入后再次执行同一帧。

事务要求需要实际故障注入验证，不能只根据 Python 状态快照断言组织状态也已回滚。

## 5. 逐入口迁移

| 入口 | 改造方式 |
| --- | --- |
| ExternalMotionDriver.submit | 兼容包装，调用 input_motion(self, payload) |
| CoupledSession.submit / MotionBridge.submit | 同一函数的薄包装；共享相应会话上下文 |
| 各 step(payload) | 兼容输入走统一函数，随后原有执行流程；只暂存一次 |
| MotionBridge.prepare/apply_inputs | 合并规则移入输入核心；apply_inputs 只消费/积分，不再次解析无新输入 |
| CLI stdin | 原始 JSON 文本进入统一函数，调度独立 step |
| JSON replay / HYCtissue.input_sequence | 使用共享严格文件加载与全轨迹预检，逐阶段走统一函数 |
| manual_input / external_scene 滑块、键盘 | 只生成 payload；通过公开快照读取有效待执行目标 |
| CoupledSession.run_stages / endpoint_payload | 保留演示几何转换，生成 payload 后走同一入口 |
| 旧导入路径 | 保留现有薄转发；实际输入实现仍在 HYC 内 |

不同时修改教师场景轨迹、夹持/材料参数、输出图像或实际关节算法。
底层 normalize_motion_input 可保留兼容导出，但运行入口使用同一内部规则；不得复制一份“新输入函数专用”校验。

## 6. 执行步骤

### I0. 冻结当前输入语义

记录源码/DLL/config/input 哈希，保存 Python 和 coupled 的短回放输出、提交次数与用户帧/原生子步。
登记暂停多次输入、持续速度、绝对位姿取消速度、关节范围、切割许可和重置行为。
当前键盘连续切割切换若发现不基于 pending，记录为独立输入缺陷，避免误当成后端物理变化。

### I1. 定义函数与共享上下文

确定 input_motion、InputContext、InputReceipt 的协议和生命周期。
迁移现有规范化与合并逻辑，先接 Python MotionBridge；旧 submit 作为包装继续通过现有测试。
先验证全消息原子性、空输入、无外部数组别名和多次暂存，不创建 CUDA 会话。

### I2. 接入主耦合链路

让 CoupledSession 与外层驱动共享上下文，替换私有 pending 回滚与消费。
保持 LCS_HYC_Submit/LCS_Step 的调用次数和 CUDA 实际推进所有权，验证有/无 payload 的单帧。
这一阶段不修改 HycCommand ABI、惯性参数、接触公式或 DLL；输入封装本身不需要扩展 native 结构。

### I3. 迁移文件、stdin、键盘与演示

统一严格 JSON 文本/文件解析；HYCtissue.input_sequence 使用全轨迹预检。
窗口只生成标准输入并调用统一入口；待执行查询改用公开快照。
回放保留原 dt_s/steps 调度与步长不匹配拒绝规则，不自动重采样。

### I4. 删除重复规则，保留兼容与文档

确认所有运行输入汇入一个函数，再清理重复的 Mapping/JSON/合并实现。
更新 external_io、instrument_driver、ExternalMotionDriver 与 HYC 总 README 的调用图和示例。
记录原接口兼容矩阵，检查导入不会创建会话或 DLL，不引入循环导入。

## 7. 验收矩阵

| 检查 | 应证明的行为 |
| --- | --- |
| 字典、JSON 文本、严格文件回放 | 同样的指令获得相同目标与单帧结果；重复 JSON 键被拒绝 |
| 多次暂存不 step | 两器械实际角/底座、用户帧和 native_substeps 都不变 |
| 单次/多字段/两器械输入 | 逐字段合并，最后合法提交生效，全消息原子性 |
| 非法字段/范围/四元数/非有限数 | 拒绝完整消息，保留此前合法待执行输入 |
| 持续速度与绝对位姿 | 持续、显式置零及对应取消规则正确 |
| 世界底座角速度 | 旋转积分使用原世界轴语义，不被误当作腕部关节速度 |
| 暂停多次键盘增量/切割切换 | 依据 pending 累积，不依据陈旧实际值覆盖 |
| step(payload) 与 input_motion+step | 单帧目标、步数和原生推进一致，无双提交或双积分 |
| 后阶段非法的轨迹文件 | 第一帧之前拒绝；HYCtissue 与外部驱动行为一致 |
| 关闭、reset、旧上下文 | 已关闭/旧句柄失效，重置后无持续速度/切割许可残留 |
| 输入与原生故障 | 按失败边界处理；不假装回滚已经推进的组织 |
| 后续惯性模式兼容 | 输入不写 q_actual/qdot_actual，渲染继续读取实际反馈 |

现有测试直接使用项目 Python，在 VS Code CMD 终端运行，不创建或调用 .cmd 文件：

```cmd
cd /d C:\Simulation_Study
.venv\Scripts\python.exe -B -m unittest HYC.senario_control.HYC_TEST.test_external_io HYC.senario_control.HYC_TEST.test_motion_bridge HYC.HYC_External_Driver.test_driver HYC.HYC_External_Driver.test_cli -v
.venv\Scripts\python.exe -B -m unittest HYC.HYCtissue.test_coupling HYC.HYC_External_Driver.test_coupled_driver -v
```

真实 coupled_driver 测试会创建渲染对象；纯输入和纯 Python 测试先单独执行。
实施时为本次新增语义补有意义的输入整合测试：严格 stdin、共享上下文、键盘 pending、故障事务和入口等价性。
实施阶段已执行上述测试范围及新增输入整合、故障和兼容测试；具体分组与结果见实施报告。

性能记录输入解析/合并耗时和 Python/coupled 单步 p50/p95，先保持物理预算不变。
统一一个公共函数提高接口一致性；它本身不保证 CUDA 或组织求解加速。

## 8. 交付与回退

交付物：一个公共输入函数、共享 InputContext、旧入口薄包装、全部来源迁移、输入语义与故障测试、更新后的调用文档。
出口条件：各入口等价、暂停/持续输入正确、无实际状态写入、无双推进、当前轨迹/夹持/剪切短回归通过。
输入重构可独立回退到基线 Python 文件；由于这一阶段不改 ABI/DLL，避免把回退与物理候选混在一起。
新惯性/力矩字段以后按主 runbook 的 ABI 和动力学步骤另行实施。

## 9. 外部函数直连驱动与 JSON 效率评估

### 9.1 结论与当前证据

推荐把同一 Python 进程中的“外部函数返回命令对象 → 统一输入函数 → 驱动 step”作为主要调用路径。
JSON 保留用于文件回放、可读日志和已有文本通信兼容，不要求内部模块先序列化再反序列化。
JSON 的便利与性能要按使用位置判断，不能把使用 JSON 的所有场景都判为低效。

| 当前路径/证据 | 实际行为 | 评估 |
| --- | --- | --- |
| [ExternalMotionDriver.step/submit](/C:/Simulation_Study/HYC/HYC_External_Driver/driver.py) | 已直接接收 Mapping，进入 MotionBridge/CoupledSession | 同进程函数直连已经可用，不必先实施新接口或 JSON 通道 |
| [normalize_motion_input](/C:/Simulation_Study/HYC/senario_control/external_io/motion_input.py) | 检查 Mapping、数值/范围和四元数，不执行 JSON 编解码 | 字典是内存对象，不等于 JSON 文本；字段形式相似不代表发生序列化 |
| [HycCommand 打包](/C:/Simulation_Study/HYC/HYCtissue/coupling.py:72) | Python 目标打包为 ctypes 数值结构，两把器械各 48 字节 | 进入 DLL 的命令是 96 字节的结构数组，不是 JSON |
| [JSON replay](/C:/Simulation_Study/HYC/HYC_External_Driver/driver.py) | 回放开始先加载/预检整条文件，每阶段提交一次，再执行多个 step | 文件加载开销主要在启动/预检阶段，不能按每帧重复解析估算 |
| [CLI stdin](/C:/Simulation_Study/HYC/HYC_External_Driver/cli.py) | 每行文本进入统一输入的严格 JSON 解码；反馈 json.dumps，并 print/flush | 存在逐帧文本编解码与管道阻塞，反馈包含多组变换，需分别计时 |
| [HYCtissue/原生步进](/C:/Simulation_Study/HYC/HYCtissue/coupling.py:147) | 提交目标、组织物理子步、观测与状态回读 | 避免 JSON 不等于消除 GPU/CPU 同步、组织求解或观测拷贝 |

本节首次判断来自源码检查，未运行输入微基准或 JSON/直连全链路对照，因此不提供未经测量的提速倍数或 FPS 结论。
后续已补充 [全链路瓶颈 Runbook 与短计时](/C:/Simulation_Study/HYC/runbooks/chain_performance/RUNBOOK.md)，其中分别记录原生步进、观测、表面读取及反馈 JSON 编码；该短样本仍不等同于 JSON/对象输入路径的完整性能对照。
同进程实时路径中，没有必要增加 Python 对象→JSON→Python 对象的往返；直接调用的收益和整帧占比仍需测量。

### 9.2 推荐调用链与职责

```text
外部控制/规划/采样函数
  → 内存中的一条命令 Mapping（后续可用类型化命令）
  → input_motion：统一校验、合并、原子暂存
  → driver.step：一次消费与明确的时间推进
  → coupled 模式：HycCommand → DLL → CUDA 子步与组织求解
  → 实际反馈对象 → 外部控制函数下一次采样

JSON 文件 / stdin（可选来源）
  → 对应读取/严格解析适配
  → 同一个 input_motion

记录日志（可选）
  ← 已接受的命令、采样后的实际反馈
```

外部函数负责计算目标、控制策略或采样设备；统一输入函数负责输入规则；驱动负责消费和时钟；CUDA 负责实际关节/组织运动。
外部函数不能直接调用 LCS_HYC_Submit、写内部器械状态或绕过 InputContext，否则会丢失合并、失败事务和单步所有权。
避免为每个输入新建 ExternalMotionDriver/CoupledSession；会话与设备资源初始化一次，在后续调用中复用。
函数直连取消序列化，但仍保留范围、有限值、互斥字段与边界单位检查。

### 9.3 当前已经可用的外部函数直连

以下也可直接使用兼容的 step(payload) API，不读写 JSON、不创建显示窗口：

```python
from HYC.HYC_External_Driver import ExternalMotionDriver

def external_controller(frame):
    # 外部函数返回目标命令；可按上一已完成帧的反馈决定下一步目标。
    target_pitch = 10.0 if frame.time_s < 1.0 else 0.0
    return {"grasper": {"pitch_deg": target_pitch}, "is_cutting": False}

with ExternalMotionDriver(mode="coupled", scene="wall-traction") as driver:
    for _ in range(60):
        command = external_controller(driver.frame)
        frame = driver.step(command, include_surface=False)
```

已有 submit+step 同样可用，尤其适合暂停/暂存：先 driver.submit(command)，之后调度 driver.step()。
step(payload) 内部已消费这次输入；不要再额外 submit 相同 payload，然后又对同一命令调用第二次 step。
同一静态关节目标可只提交一次，然后连续 step；只有控制器产生更新时才需要重新输入。持续速度保留原持续规则。

统一函数已实现，推荐显式连接：

```python
command = external_controller(driver.frame)
input_motion(driver, command)
frame = driver.step(include_surface=False)
```

这保持老师要求的一个公共输入函数；外部函数是命令生产者，input_motion 是命令消费者，两者通过内存对象衔接。
driver.step(payload) 和 submit(payload) 可作为兼容入口，内部转发到同一输入实现。

### 9.4 若需要驱动自动采样外部函数

第一轮优先采用调用方显式循环，改动小，采样次数、失败位置和时间推进容易审查。
若老师要求“注册一个函数，由驱动每帧调用”，可另增加输入源绑定方法，例如拟议的 `driver.set_input_source(controller)`；它只注册来源，不增加另一套命令校验。
该回调接口目前不存在，不应在文档中当作已经可运行的 API。

建议回调契约为 `controller(context) -> Mapping | None`，context 包含上一已完成帧的只读摘要、会话 dt_s、下一用户帧编号和有效待执行目标。
如控制策略需要组织节点，可明确选择较大反馈快照；默认不用每次为回调深拷贝整套组织数据。
None 表示无新输入，并不是停止仿真或清零持续速度；停止/退出通过单独的调度控制表达。

回调执行顺序：

1. 驱动外层 step 开始，检查生命周期和重入。
2. 用上一已接受状态构造回调上下文，调用来源一次。
3. 返回命令时调用 input_motion，然后进入该帧的正常消费和执行。
4. 物理完成后更新实际反馈；下一次回调读取这份已完成反馈。

每个用户帧最多采样一次，不能在每个材料迭代/CUDA 子步重复调用 Python 外部函数。
为避免隐式优先级，自动来源启用时不同时接受手动/显式 step(payload) 输入；需要混合来源时先在显式调度层合成单条命令并登记优先级。
回调不得递归调用同一驱动的 step/reset/close/input_motion；提供重入错误，避免双推进和中途状态修改。
回调异常或非法返回在物理推进前终止该次 step，保持帧、实际状态及原待执行命令；不自动回退到旧命令继续推进。
reset 后显式重新绑定来源，或定义清晰的绑定保留策略；第一轮建议解除绑定，避免闭包保留旧会话状态。

该回调只负责生成下一步目标。上一帧反馈用于控制器决策是正常的外层反馈采样，不替代同一个 CUDA 子步中的接触/惯性联合求解。

### 9.5 调用线程、采样频率与进程边界

| 条件 | 建议 |
| --- | --- |
| 外部函数与 HYC 位于同一 Python 进程 | 直接返回 Mapping 并调用统一输入；第一轮不增加序列化 |
| 已接入 Python 的 NumPy/设备采样函数 | 小命令可使用标量/元组/数组；接收时生成独立快照，防止采样线程后续修改 |
| 外部 C/C++ 已通过 Python 扩展/FFI 接入 | 包装为同一命令对象进入统一规则；只有实测有必要才增加类型化/二进制快捷路径 |
| 外部程序是不同进程、不同机器或独立设备通道 | 无法直接传 Python 函数引用；仍需 IPC/网络适配，依据吞吐和延迟选择文本或二进制 |
| 外部采样速度低于仿真 | 沿用上一合法目标并继续仿真；持续速度和失效规则必须明确 |
| 外部采样速度高于仿真 | 在明确队列语义下消费更新，禁止采样线程并发推进同一原生会话 |

当前会话/原生状态不应假定线程安全；原生调用与物理时钟由一个执行线程持有。
耗时或阻塞的设备采样可在来源线程完成，通过有界消息队列传递命令，执行线程在用户帧边界取命令。
不是所有消息都能任意“只留最新”：完整状态目标可采用最新快照，部分字段更新需按顺序合并，切割许可/释放等边沿事件需保证消费语义。
若加入序号、采样时间、过期策略或超时，放在来源适配/调度元数据中，保持基本运动 payload 的字段规则一致。
控制采样频率、用户帧频率、CUDA 子步频率和显示频率分别记录；直连 Python 不代表获得硬实时保证。

第一轮继续按现有外层帧采样控制输入。若需要更高频率，应另评估控制/物理子步与最小反馈接口，不通过增加 Python 回调次数伪造物理子步。

### 9.6 性能测量 Runbook

固定 payload、用户帧/子步、配置、DLL、渲染/表面开关、反馈选择和日志开关，比较以下路径：

| 候选 | 测量目的 |
| --- | --- |
| R0：已有 Mapping → driver.step | 当前无 JSON 的真实 API 基线 |
| R1：外部函数 → Mapping → driver.step | 外部控制计算与直接提交的端到端开销 |
| R2：外部函数 → Mapping → input_motion → step | 统一入口实施后的额外/减少开销及语义一致性 |
| R3：相同命令 JSON 文本 → 解析 → 相同驱动 | 隔离文本解析与对象创建成本 |
| R4：每帧 dumps+loads 往返再进入相同驱动 | 量化可避免的同进程序列化；作为对照，不当成当前所有路径现状 |
| R5：stdin/管道 + JSON 反馈输出 | 单独测文本通信、反馈序列化、flush 和阻塞，不与纯解析混为一项 |
| R6：预加载文件回放 | 区分一次性预检与每阶段/每帧消费成本 |

计时边界分开记录：外部控制函数、JSON 编解码、规范化/合并、底座派生与 ctypes 打包、原生步进、观测回读、表面读取、输出/flush。
CPU 使用 perf_counter_ns，分别记录暖机后 p50/p95/p99、吞吐、端到端命令到接受帧的延迟，以及内存分配与队列等待。
输入微基准可从数千次重复开始，分多轮报告；它只测输入处理，不能据此宣称完整组织模拟达到同样吞吐。
原生计时须包含明确的 GPU 完成边界，GPU 核函数时间与主机调用/回读时间分开统计，不只测异步 launch 返回时间。
R0/R1 等默认关闭日志/显示；实际应用需要日志时另测同频率日志，避免把关闭日志的收益归因于更换 JSON。

include_surface=False 避免请求表面输出，但当前 observe 仍回读组织观测，包括节点；外部函数直连不会自动消除这一成本。
如果只需要角度/载荷且观测成为瓶颈，再独立设计最小反馈采样接口，并定义读回频率；本次输入直连不改 DLL/ABI。
先测量再决定是否需要类型化命令、固定缓冲、批量输入或 IPC 二进制协议；小规模 Mapping 输入不应仅凭“字典”就被认定为主要瓶颈。
复用缓冲时仍需保证提交快照稳定，不能以“零拷贝”为名暴露被外部并发修改的命令。

### 9.7 实施顺序与验收

1. **F0：现在即可直连。** 外部函数返回 Mapping，通过现有 driver.step/submit 接入，复用同一会话；不改变输入/物理规则。
2. **F1：统一输入入口。** 按 I1/I2 实施 input_motion，让 Mapping 成为默认对象路径，JSON 走可选来源适配；保持旧 API 兼容。
3. **F2：需要时绑定回调。** 定义只读上下文、采样时机、重入、异常、重置与来源互斥；复用 F1 的同一校验/合并。
4. **F3：完成测量。** 按 R0～R6 分解端到端延迟，保留所有配置和基线；只针对已测出的瓶颈增加快捷路径。

验收补充：

- Mapping 直连过程禁止调用 JSON 编解码/文件 IO/子进程，返回相同命令时与现有基线目标、单帧和子步一致。
- 外部函数计算失败、返回非法值、输入对象随后被修改时，不产生部分命令或实际状态污染。
- 回调每用户帧调用一次，不能递归推进或在 CUDA 内部反复触发；没有回调时原行为保持。
- JSON 可选路径仍严格处理重复键/非有限数，且与对象路径具有同样命令语义。
- 多来源、队列、None、暂停、持续速度、切割事件、关闭和重置都有明确且可测试的规则。
- 反馈用于下一目标，不从 Python 额外推进实际关节；同子步接触/惯性响应仍按主 runbook 实现。

input_motion 与现有来源迁移已实现；自动回调绑定、线程队列和性能候选尚未实现。新增语义与真实 GPU 的验证记录见 [实施报告](/C:/Simulation_Study/HYC/docs/input_integration_implementation.md)。
