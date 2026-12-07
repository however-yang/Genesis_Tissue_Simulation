# HYC 全链路瓶颈评估与优化 Runbook

日期：2026-12-02。范围：外部控制输入 → Python 驱动 → CUDA 运动/组织子步 → 切割与重建 → 观测/表面回读 → Genesis/OpenCV 显示 → 日志输出。
状态：完成源码审计和两次无窗口短计时；未修改求解器、配置或默认 DLL。完整夹持/扭转/切割与显示性能仍需按本 runbook 补测。

关联文档：[输入整合及函数直连](/C:/Simulation_Study/HYC/docs/input_integration_runbook.md)、[惯性/力矩/乘子](/C:/Simulation_Study/HYC/docs/lagrange_multiplier_runbook.md)。

## 1. 当前结论与优先级

本次肾脏初始保持样本的首要瓶颈是原生步进，约占无表面 step 平均耗时的 88%；其次是完整观测回读。
显示路径有固定整帧等待、CPU 表面处理和重复器械放置，需独立测量；不能用无窗口结果代替窗口 FPS。
当前直接 Mapping 输入没有 JSON 编解码，JSON 不构成所有模式的共同瓶颈。

| 优先级 | 问题 | 证据状态 | 下一步 |
| --- | --- | --- | --- |
| P0 | 原生步进：材料 CG、局部扫掠、接触/组件处理及同步 | 本次短样本实测原生占主导；细项为有扰动诊断 | 在生产图执行模式下做 GPU 时间线，再对主耗时项做等价优化 |
| P0 | 窗口每轮固定 waitKey(dt)，计算/渲染时间额外叠加 | 源码确认，未测实际窗口时长 | 明确调度目标，改为按 deadline/剩余时间等待；保留事件响应 |
| P1 | 全量观测与多个小型读回 | 本次观测均值 4.69 ms；每帧多个接口调用 | 按反馈需求分层，审计侧效应后合并小读回与复用缓冲 |
| P1 | 表面 CPU 回读/处理/再上传及强制渲染 | 表面回读实测；渲染部分源码审计 | 将显示频率与物理频率分开，保留接触需要的重建 |
| P1 | 子步小同步与状态查询串行化 | 源码确认，耗时包含在原生步进 | 记录每次同步的因果依赖，逐项迁移设备元数据 |
| P2 | 包装层重复输入规则、矩阵↔四元数转换、重复器械显示放置 | 源码确认；本次输入消费与打包总均值约 0.62 ms | 与输入统一计划衔接，先做语义不变的清理 |
| 条件 P0/P2 | stdin/JSONL 每帧编码、写入、flush、慢控制器 | 编码短样本实测；IO/控制器未测 | 单独计时，不把 IO 阻塞归因于 CUDA |

上述优先级适用于这次证据与当前架构，不代表所有组织、阶段、机器和输入源都有相同排名。

## 2. 文件夹与已保存证据

```text
HYC/runbooks/chain_performance/
├── RUNBOOK.md
├── environment.json
├── tools/measure_headless.py
└── results/
    ├── baseline-01/   未启用原生 profiler，12 帧暖机 + 60 帧计时
    └── sections-01/   原生分段诊断，12 帧暖机 + 30 帧计时
```

[计时脚本](/C:/Simulation_Study/HYC/runbooks/chain_performance/tools/measure_headless.py)、[环境](/C:/Simulation_Study/HYC/runbooks/chain_performance/environment.json)、[基线摘要](/C:/Simulation_Study/HYC/runbooks/chain_performance/results/baseline-01/summary.json)、[原始样本](/C:/Simulation_Study/HYC/runbooks/chain_performance/results/baseline-01/samples.json)、[元数据](/C:/Simulation_Study/HYC/runbooks/chain_performance/results/baseline-01/metadata.json)。

硬件：RTX 5070 Laptop GPU，驱动 581.29，显存 8151 MiB；Python 3.11.15。
加载 DLL：`C:/Simulation_Study/HYC/HYCtissue/native/bin/LiverCudaSim.dll`。
DLL SHA256：`6cc2f6c1765d858c15bc3fcae6540b237dcd891ffac8eff601b7601266ce5591`。
配置 SHA256：`70f0db8e54f5f8effd1ceb938112cf42c8b51494c7181003980cdaf6b5a59166`。
工作区 HEAD：`afdaa23a1e788dc24490f4ee8ff7a2adbc66edd1`；检查时没有已跟踪源码差异，新增内容为文档、计时工具和结果。
计时脚本 SHA256：`5395bf9d439337799e17cf6dd75628cc404e1a9c1561ea7201d56e7349f706a1`。
场景 kidney，354,200 节点，35,416 表面三角形，dt=1/30 s，3 个子步，contact_model=2，refine 上限=8。
样本处于初始保持、切割关闭、grip_points=0；不能描述为已取得真实夹持的受载扭转基线。

## 3. 本次实测结果

### 3.1 无窗口分段时间

| 分段 | 平均 ms | p50 ms | p95 ms | 计时含义 |
| --- | ---: | ---: | ---: | --- |
| 完整 step，不在 step 中请求 surface | 71.538 | 71.186 | 75.424 | 包含下列输入、原生、观测和同步项 |
| LCS_Step | 62.856 | 62.618 | 65.870 | 接触准备、物理子步、切割 tick/可能重建、部分旋转/拓扑处理及同步 |
| observe | 4.693 | 4.348 | 7.374 | 节点/标记及状态读回、分配和检查；包含其 Get* 子调用 |
| LCS_Finalize | 1.750 | 1.716 | 1.995 | 旋转计算、表面重建、拓扑提交 |
| HYC controls 回读 | 0.641 | 0.463 | 1.032 | LCS_HYC_Read 与数组拷贝/检查 |
| 命令 ctypes 打包 | 0.568 | 0.520 | 0.876 | 底座矩阵转四元数、目标打包、float32 有限值检查 |
| Python 其他残差 | 0.426 | 0.384 | 0.628 | 函数调度、帧构造等未单列项与包装计时误差 |
| LCS_RefineContactSurface | 0.291 | 0.266 | 0.435 | 本样本未形成高成本受载修复，不等于八次修复都运行 |
| Python 状态同步 | 0.170 | 0.145 | 0.262 | 同步角/目标/反馈与检查 |
| 原生命令提交 | 0.061 | 0.053 | 0.114 | 两把器械的 HYC 提交 |
| 输入消费 | 0.049 | 0.044 | 0.082 | 本样本无新运动 payload 的消费，不包括外部控制器计算 |
| 重力设置 | 0.031 | 0.027 | 0.068 | 原有重力 ramp 调用 |
| 表面读取，单独采样 | 3.763 | 3.377 | 6.345 | 在 step 结束后读取；不包含在上述 step 时间中 |
| 反馈 JSON 编码，单独采样 | 0.330 | 0.285 | 0.494 | frame_record+json.dumps；不含写文件/flush/stdin 解析 |

嵌套项不能再次相加：observe 包含 LCS_GetCornerPos 等；HYC controls 包含 LCS_HYC_Read。
p50/p95 分项不能相加得到完整帧分位数，优化后必须重新采样完整帧。
71.538 ms 的 step 均值倒数约为 14 帧/s，仅为该串行短样本的时间换算，不是实测窗口 FPS 或长期性能保证。
会话逻辑 dt=33.333 ms 并不意味着现实时间能够达到 30 Hz；若以 30 Hz 为目标，当前无显示 step 已超出预算。

会话构造约 3.365 s，不含 Python 启动/模块导入和 Genesis 相机初始化；冷启动与稳态分别评估。
脚本每帧在 step 外额外读取 surface 和编码反馈，这会改变采样节奏/缓存状态。后续严格 A/B 需分开“完全不读表面”与“每帧读表面”的独立运行。
本次使用 Python 包装计时，未给出无插桩误差、重复运行置信区间、GPU 功耗/温度或后台负载，因此结果是初始定位依据。

### 3.2 原生分段诊断

[诊断分段](/C:/Simulation_Study/HYC/runbooks/chain_performance/results/sections-01/native_sections.txt)、[诊断摘要](/C:/Simulation_Study/HYC/runbooks/chain_performance/results/sections-01/summary.json)。
原生 section profiler 会改变部分 captured graph 的执行方式；诊断 step p50 为 83.935 ms，不能替代生产基线的 71.186 ms。
分段计时是相邻 CUDA 标记间的时间，归入后一个标记名；可能包含 CPU 提交/同步造成的 GPU 空隙，不全是单个核函数纯执行时间。

| 诊断标记 | 30 帧累计 ms | 平均每用户帧 ms | 线索 |
| --- | ---: | ---: | --- |
| cg: iterations | 380.153 | 12.672 | 材料 Krylov/多重网格相关迭代 |
| loop: local sweeps | 264.699 | 8.823 | 八色组织局部扫掠与相互作用组装 |
| loop: contact discovery | 195.978 | 6.533 | 接触查询/刷新 |
| loop: manifold, contact marks | 153.204 | 5.107 | 接触流形与标记维护 |
| loop: coarse modes | 151.045 | 5.035 | 低频/粗模式处理 |
| pre: predictor, recovery query | 138.771 | 4.626 | 预测与恢复查询 |
| substep prologue | 132.999 | 4.433 | 活性、碎片接触、预测等 |
| cg assembly: stencil and residual | 127.775 | 4.259 | 材料组装 |
| cg: assembly | 121.689 | 4.056 | 组装阶段后续工作；按实际标记范围解释 |

下一步应在图执行保持开启时用事件/时间线确认 kernel、主机空隙和同步占比。不能直接按上表减少迭代次数或接触查询。

## 4. 全链路逐段审计

### 4.1 外部输入与 Python 调度

已有外部函数可直接返回 Mapping 进入 driver.step/submit，无 JSON 必经往返。JSON 文件在回放前预检，stdin 才是逐帧文本路径。
优先统一输入规则、避免无新输入时重复 prepare({})、复用配置和命令缓冲，保留整个消息原子性。
将底座姿态在矩阵/四元数之间反复转换的成本单列；是否保留规范化四元数需检查原生反馈与 Python 同步语义。
两把器械的 FK 计算不能仅因在 GPU 上就假定是大瓶颈；它们只有少量状态，本次输入+打包均值约 0.62 ms。
优化这一项不能解决 62.86 ms 的原生主耗时；仍值得为统一接口和减少误用而整理。

### 4.2 CUDA 子步、材料与接触

[子步分派](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/xpbd/xpbd_solver.cu:3543) 与实际 Settings 决定运行路径。统一路径包含材料 CG、局部扫掠、接触、粗模式、体积可行性和碎片处理。
记录运行分支、活动节点/tet、接触见证数量、颜色扫掠数、CG 预算/残差、图重建次数和碎片数量，区分不同阶段。
优化候选先保持同样数学模型和预算：内存访问/数据布局、工作列表与组装缓存、核融合/批处理、图缓存与稳定的分配容量。
接触/拓扑/材料 Jacobian 的缓存只在正确失效条件下使用；不能按“没有切割”就认定全部接触几何不变。
图执行已有实现，不能把“启用 CUDA Graph”作为尚未实现的新优化。应定位图失效、实例化、更新与 launch 成本。
将 host-stall 与纯 GPU 计算分开：D2H 等待包含前面未完成的工作，不应全部解释成 PCIe 带宽问题。

### 4.3 子步同步与 HYC 元数据

[hycAdvance](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/hyc_integration.cuh:180) 在每个子步回读 HycTargets，再更新夹持/剪刀元数据。
[physics_step](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/physics.cu:390) 帧末同步；[recon](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/dc_recon.cu:540) 重建结束也同步。
小传输的数据量并不一定大，但会强迫 CPU 等待。需画出依赖表：哪些 host 决策必须读，哪些可在设备上完成，哪些状态仅用于每帧回报。
优先保持实际工具状态唯一，迁移已证明可迁移的设备锁存/元数据；保持切割时同子步拓扑与接触更新。
不能只把 cudaMemcpy 改成 Async 就宣称提速；需要正确 stream、固定页缓冲、事件依赖、生命周期与真正可重叠的工作。
不能直接删除帧提交/错误检查同步，或将反力交给 Python 后下一帧补算实际转角。

### 4.4 切割、Finalize 与接触修复

[LCS_Step/Finalize](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/src/plugin_api.cpp:132) 均涉及粒子旋转/拓扑相关工作；子步切割后还可能提前重建以供下一子步接触。
两个旋转计算看似重复，但原设计允许 Step 与 Finalize 之间改变拓扑。集成链是否可用有效 revision 去除一次，需要验证该链的实际调用顺序和消费者。
LCS_RefineContactSurface 上限为 8，并有深度/停滞退出；不要把上限当成每帧实际次数。
本次初始保持的 refine 仅约 0.29 ms，受载/切割后可能显著增加；需记录实际次数、depth 改善、停滞与重建次数。
切割后的低效可能来自流形扩大、碎片数增长、体积修复或图失效，应按事件帧单列而非只看整段均值。
禁用切割 tick、跳过接触修复或减小材料预算不属于默认等价优化，需要独立物理候选验收。

### 4.5 观测与表面回读

[observe](/C:/Simulation_Study/HYC/teacher_dependencies/endoscopic_tissue/native_backend.py:388) 每帧分配并回读全部节点和核心标记，再用多个 Get* 查询工具/剪刀/载荷。
354,200 节点的 xyz float32 约 4.25 MB，标记约 1.42 MB；邻接表约 8.50 MB，仅在拓扑 revision 改变时读取，当前已有缓存。
本次每个用户帧 step 路径有 16 个记录到的原生 check 调用；其中几个查询还会触发内部观测/同步，不只是一段 memcpy。
低风险候选：复用数组但返回独立或版本化只读快照，避免外部帧因缓冲覆盖而变化。
随后增加按需反馈层：控制所需角度/载荷、组织诊断、完整节点、显示表面分别选择频率。保持现有完整反馈兼容入口。
合并小反馈包需定义 ABI/version/size；现有 LCS_GetToolFeedback 的实现拒绝 g_scissorsMode，不能直接套用到当前剪刀耦合链。

surface 每次约产生 4.67 MB 的位置、法向、索引与 anchors 数组，其中索引是 CPU 生成的顺序索引，设备位置/法向/aux 又分别读取。
计时显示其单独读取均值 3.76 ms。可以复用顺序索引与容量，但 anchors/三角形材料身份可能在同数量下重排，不能仅按数量缓存 UV。
include_surface=False 只避免 Python 表面请求；LCS_Finalize 仍重建表面，原生接触也使用该几何，因此不代表禁用重建。
如要区分渲染网格更新与接触几何维护，需要单独的原生设计与正确性验证。

### 4.6 Genesis/OpenCV 显示

[CoupledView.update_frame](/C:/Simulation_Study/HYC/HYCtissue/coupled_view.py:22) 先用父类更新/放置器械，再用 actual 矩阵覆盖，器械放置有重复工作。
[rendering.update](/C:/Simulation_Study/HYC/HYCtissue/rendering.py:398) 做表面材料分组、投影/UV、索引处理与 GPU buffer 更新。部分 CPU 结果可以按可靠的布局/材料版本缓存。
[rendering.render](/C:/Simulation_Study/HYC/HYCtissue/rendering.py:495) 强制渲染后，经 RGB 像素回读、畸变 remap、色彩转换、暗角和文字叠加，再 imshow。
固定相机不意味着图像内容或光照相关数据全部不变。渲染频率/分辨率/后处理属于显示预算变化，应明确登记。
优先去重器械放置、减少未变化属性上传、按显示需要采样最新实际帧；中期再评估 GPU 渲染缓冲/互操作，不能假定已有导出即可用于 Genesis 零拷贝。
当前 FixedKidneyDisplay(headless=True) 仍构造 view，check_frame 也会渲染阶段边界；CLI 的 headless 不能自动等同于完全不创建 Genesis。
本次计时直接使用 CoupledSession，没有创建 view；完整显示性能尚未测量。

### 4.7 窗口等待与时钟

[MotionViewer.show/manual](/C:/Simulation_Study/HYC/HYC_External_Driver/viewer.py:26) 每轮用 waitKey(round(dt*1000)) 等待整帧时长；其他显示入口也存在相同形式。
若计算+渲染已经耗时 T_work，再等待 dt，串行周期近似 T_work+T_wait，而不是 max(T_work, dt)。此处源码确认，实际等待还受 OS/窗口事件影响。
显示回放建议用单调时钟 deadline 与剩余预算等待；超预算时继续处理事件，并记录落后量。
分别定义离线尽快回放、实时控制和暂停模式，明确物理落后时是降显示频率、限制积压还是主动报告不能实时运行。
cv2.waitKey 仍负责窗口事件，不能无条件删除；暂停/hold 的等待是用户控制，不计入正常稳态帧耗时。
避免无限补帧造成输入饥饿，也不能靠跳物理帧伪造加速。目标 dt 与现实时间、显示帧数分别记录。

### 4.8 日志、输入源与其他程序

stdin 会逐帧解析输入、编码反馈、print/flush；JSONL 写出也会 flush，可能因消费方/存储慢而阻塞。
输入函数计算时间、队列等待、标准输出消费等待单列。对小命令无需先改二进制 IPC；已有同进程函数直连可立即使用。
可配置汇总反馈、日志采样频率和批量写入，保留切割/释放/错误等事件日志；这属于 IO 策略变化，不能与求解器优化混称。
跨进程/设备仍需传输适配，单进程引用无法代替 IPC。不要让输入线程并发调用全局原生会话。

## 5. 可复现测量步骤

### A0. 冻结与记录

记录版本/dirty diff、脚本与 DLL/配置/输入哈希、GPU/驱动/功耗模式、Python、节点/tet/表面大小、dt/子步、材料预算、contact_model、guided。
把进程启动、会话初始化、图首次捕获/首次渲染与暖机后的稳态分开。
初始保持、取得真实夹持、单轴/三轴扭动、接触不切割、实际切割、释放/碎片各自登记状态和区间。
控制器输入、随机种子、记录方式保持一致；同一机器至少做多轮独立运行，避免将热状态/后台负载当成优化收益。

### A1. 运行已提供的短计时脚本

在项目根目录的 VS Code CMD 终端直接调用 Python，不创建或调用 .cmd 文件。输出目录必须不存在；用新的编号避免覆盖证据。

```cmd
cd /d C:\Simulation_Study
.venv\Scripts\python.exe -B HYC\runbooks\chain_performance\tools\measure_headless.py --scene kidney --frames 60 --warmup 12 --profile off --output HYC\runbooks\chain_performance\results\baseline-02
.venv\Scripts\python.exe -B HYC\runbooks\chain_performance\tools\measure_headless.py --scene kidney --frames 30 --warmup 12 --profile sections --output HYC\runbooks\chain_performance\results\sections-02
```

本次实际已运行 baseline-01 与 sections-01，全部样本完成，用户帧/原生子步计数与无切割检查通过。
脚本是初始保持探针，不是完整运行器；surface/JSON 在 step 后单独采样，数据采集结束后才批量写出。
--profile events 可调用已有较粗事件接口；--profile sections 会扰动图执行。若部署 DLL 不支持接口，保存失败记录，不能当成已取得 GPU 分段证据。

### A2. 补齐运行矩阵

先扩展独立评估运行器的显示/反馈/采样开关，再执行以下独立运行；表中功能不是已有脚本支持的全部命令行选项。

| 模式 | 保留的工作 | 用途 |
| --- | --- | --- |
| M0 原始 coupled，无显示，无额外表面/日志 | 完整默认物理与当前必要反馈 | 纯链路生产基线 |
| M1 M0 + 每帧 surface | 相同物理 | 单列表面读回增量 |
| M2 M1 + view.update，不 render | 相同物理与表面 | CPU 网格组织/上传成本 |
| M3 M2 + render，不 imshow/固定整帧等待 | 相同图像处理 | 图像渲染/回读/后处理 |
| M4 正常窗口 | 相同物理与画面 | 事件、等待、现实周期与可响应性 |
| M5 stdin/日志/外部函数 | 逐种来源和输出方式 | 编解码、IO/控制器/队列阻塞 |
| M6 各阶段完整物理序列 | 夹持/扭动/切割/释放 | 阶段主瓶颈与 p95/p99 事件尖峰 |

对应输入统一 runbook 的 Mapping/JSON/回调对照；显示模式每次使用新的会话，正确释放 Genesis 与原生资源。
取得真实夹持后才进入受载扭转计时；不要用 grip_points=0 的快速结果证明真实夹持性能。

### A3. 时间线与归因

Python 分段用 perf_counter_ns；记录独占项与包含项层级，不重叠计入总和。记录端到端命令→实际接受帧延迟和 display cadence。
生产图模式下用 Nsight Systems/已有事件查看 CUDA API、memcpy、同步、CPU 空隙与关键 kernel；有需要再用 Nsight Compute 分析选定核的带宽、寄存器、occupancy。
Nsight 工具和 NVTX 集成是否可用要实际检查，本 runbook 不提供未经验证的工具路径/启动命令。
统计每子步/每事件的查询、重建、图实例化、容量增长和修复次数；不要仅以文件名判断执行路径。
禁止用关闭同步/只计 launch 返回的数字替代已接受物理帧时间。不要把 profiler 扰动后的数字报告成产品基线。

## 6. 优化候选顺序

| 候选 | 具体动作 | 改动边界与验收 |
| --- | --- | --- |
| B0 调度与重复显示 | 去除父类/子类重复器械放置；窗口按实际剩余时间等待 | 物理算法不变，暂停/单步/事件/实际姿态/画面一致 |
| B1 输入与 Python 缓冲 | 统一入口、无新输入不重解析、复用合适缓冲/姿态表示 | 输入原子性、目标与实际分离、快照无外部可变别名 |
| B2 反馈分层/合包 | 最小控制反馈与全节点/诊断分开；支持剪刀的统一反馈 ABI | 同帧一致、读回侧效应审计、切割事件和错误信息完整 |
| B3 显示数据流 | 表面布局/属性可靠缓存、减少 CPU 处理与重复上传、物理/显示频率分离 | 切后表面身份/法向/UV/实际位姿正确；不跳接触重建 |
| B4 原生 CPU 同步 | 审计锁存/CCD/拓扑元数据依赖，逐项设备化/合并 | 同子步数据依赖和全局实际状态唯一，不延迟反作用 |
| B5 材料/接触 kernel | 对已证实热点改布局、工作列表、组装、图缓存、批处理 | 首轮保持材料、接触、子步/迭代预算，残差与力学回归通过 |
| B6 算法预算候选 | 确有需要时试自适应局部预算/不同网格或约束策略 | 独立实验，登记精度/物理变化，不能当成免费等价优化 |

主耗时在原生步进，B5/B4 值得重点研究；B0/B1 的改动较小，可先交付，但不能承诺它们解决原生瓶颈。
一个候选一个原因，独立源码差异和结果，不同时更换输入、降低组织精度、加入关节惯性、调摩擦或换网格。
惯性/力矩候选按主 runbook 单独验收，其新增质量矩阵/Jacobian 会改变运行成本；先保留本次基线再测新增开销。

## 7. 验收、采用与回退

性能目标由具体运行模式确定，例如 30 Hz 的总周期预算约 33.333 ms；这是目标预算，不是当前已达成的结果。
记录总周期/原生/观测/显示 p50/p95/p99、warmup/初始化、采样到实际帧延迟、显示延迟、内存、GPU 与 CPU 使用。
在模式/阶段完全相同的多轮基线上评估候选，分项快了但端到端没有改善时，不宣称整个链路加速。

正确性至少覆盖：

- 用户帧/原生子步一致、无双提交/双推进、错误码与有限值检查保留。
- 目标与实际姿态分离；输入、回调和显示不覆盖实际受力状态。
- 真正夹持数量/保留与纯摩擦滑移、实际 gap、载荷/接触压入和组织应变/回弹。
- 切割关闭时无新增剪切断裂；切割开启时实际双刃接触、拓扑变化、碎片和退刀正确。
- 动态表面身份/数量变化、法向/材质/UV、相机固定与可见性保持预期。
- 暂停、单步、持续输入、重置、切后释放/关闭与日志消费不会遗留状态。

比较允许的浮点变化时登记容差与物理指标，不对全部候选要求 bitwise 相同，也不放宽到掩盖失效。
候选 DLL 输出到新目录，通过 CoupledSession(dll_path=...) 显式加载；不要覆盖当前 native/bin。
失败时保存输入、哈希、阶段、原始样本和错误，回退基线 Python/DLL/配置，重跑短全链路。

报告至少含：执行模式/阶段、版本与哈希、运行次数、环境、计时边界、完整总周期、独占/包含分项、profiler 扰动、物理验收、收益与剩余瓶颈。
本次完成的只是初始保持的生产计时与原生分段诊断，以及完整链路的源码评估；没有宣称完成所有阶段与显示性能验收。
