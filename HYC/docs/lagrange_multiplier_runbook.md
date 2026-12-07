# HYC 惯性、力矩与拉格朗日乘子评估 Runbook

日期：2026-12-02。范围：夹爪、剪刀、组织接触，以及腕部 Roll/Pitch/Yaw 的受力响应。
本文是评估和实验执行说明。本次只新增文档，没有修改求解器、参数、DLL、测试输入或运行结果。

## 1. 当前判断

**保留老师已有的约束求解机制；目前不建议在 HYC 全局再叠加一套拉格朗日乘子。**

下一步取决于要解决的具体问题：

| 目标 | 当前建议 | 判断依据 |
| --- | --- | --- |
| 播放目标角、夹持、三轴扭动和剪切 | 不需要为了播放动作新增乘子 | 已有 CUDA 关节推进和组织耦合 |
| 保持父子关节链连接 | 先检查关节轴、局部变换、几何绑定 | 采用关节坐标与正运动学时，连接关系通常已由表示方式满足 |
| 让组织反力使腕部减速、偏转或停转 | 先补关节动力学和接触 Jacobian，再评估乘子 | 当前角度按速度限制接近目标，没有关节惯性或接触力矩求解 |
| 改善夹持滑移、接触压入或约束残差 | 先审计实际接触路径、柔度和残差 | 不能仅凭源码出现 `lambda` 就认定当前路径已经使用或需要新增乘子 |
| 引入硬接触、远程运动中心（RCM）等额外约束 | 可做局部乘子实验 | 必须定义约束、参与自由度、质量/惯性和约束生命周期 |

这里的“像老师那样”应理解为：**复用经过验证的实际状态、有效质量、接触约束和子步耦合方法。**
它不意味着把每个关节目标角都变成硬约束，或把老师已经否决的增广接触方案直接加入默认程序。

## 2. 证据与术语

### 2.1 当前已确认的实现

| 证据 | 已确认的内容 | 不能据此推出的结论 |
| --- | --- | --- |
| [CUDA 关节推进](/C:/Simulation_Study/HYC/native/vendor/cuda/HYC_movecontrol/joints.cuh:22) | 控制角按最大角速度逐步接近目标，之后计算正运动学 | 腕部已具备完整关节动力学 |
| [实际 CUDA 接入](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/hyc_integration.cuh:59) | 子步推进 HYC 关节；目标交给原有工具预测 | 新增一个参数字段就能得到组织反力矩反馈 |
| [工具平移/开合预测](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/grasp/tool_coupling.cuh:50) | 质量、弹簧、阻尼和后向欧拉预测参与工具与组织耦合 | 三个腕部转轴也求解了转动惯量 |
| [约束乘子更新](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/xpbd/xpbd_solver.cu:518) | 源码包含 XPBD 乘子及位置修正路径 | 当前 kidney 主路径的全部材料、接触都使用这些核函数 |
| [子步分派](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/xpbd/xpbd_solver.cu) | 存在统一求解路径和其他兼容路径；部分分支会提前进入 `unifiedSubstep` | 仅阅读未被执行的兼容核函数就完成了运行时审计 |
| [当前耦合说明](/C:/Simulation_Study/HYC/HYCtissue/README.md:55) | 原生工具状态参与平移、开合和组织迭代；腕部角仍为指定运动学 | 接触力已映射成 Roll/Pitch/Yaw 的动力学角位移 |
| [统一工具块](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/solver/material/unified_vertex.cuh:654) | 当前局部矩阵为 4×4，坐标为三维工具平移和 gap | 当前器械有七个受力求解的自由度 |
| [接触位移线性化](/C:/Simulation_Study/HYC/HYCtissue/native/vendor/cuda/solver/material/unified_vertex.cuh:326) | 当前接触修正包含平移和 gapGradient | 实际腕部转角已经进入接触 Jacobian |

XPBD 指扩展位置动力学（Extended Position-Based Dynamics）。
老师的组织主求解还包含四面体有限元能量、稳定 Neo-Hookean 弹性、阻尼、体积保护和材料迭代。
不能仅凭 `xpbd_solver.cu` 的文件名把整个系统归类为纯 XPBD 或普通弹簧。
参见 [老师原项目交接说明](/C:/Simulation_Study/endoscopic_tissue/docs/handoff-a100-2026-11-02.md:11)。

### 2.2 三种不同概念

| 概念 | 含义 |
| --- | --- |
| 欧拉—拉格朗日动力学 | 从动能、势能和广义力求解运动；可以使用关节坐标，也可以采用其他等价动力学推导 |
| 拉格朗日乘子 | 在明确的约束方程中表示约束反力，并参与状态修正 |
| 增广拉格朗日 | 在约束乘子之外增加罚项并更新乘子；其更新、柔度和收敛行为需要独立验证 |

`lambdaDev`、`lambdaHyd`、接触乘子需要按所在方程和执行分支解释。
`lambdaV` 等变量可能是 Lamé 材料系数；Python 的 `lambda` 则可能只是匿名函数。
**变量名称、CUDA 执行位置、关节动力学和约束乘子不能相互替代作为证据。**

本次没有取得所指本地论文原文，因此不作“某论文要求必须加入乘子”的结论。
若以后需要复现指定论文，应先登记论文版本、页码、约束公式、乘子更新式和适用假设。

### 2.3 老师的历史实验

[kidney-33hz-plan 第 10.2 节](/C:/Simulation_Study/endoscopic_tissue/docs/kidney-33hz-plan.md:252)
记录了两种额外夹钳增广接触乘子：一种把接触推到皮层外缘，另一种保留皮层罚函数、只限制工具表面穿透。

历史记录显示：合拢开度和载荷改变，下钳口载荷上升，剪下组织出现较长的折痕；方案未采用。
[后续交接](/C:/Simulation_Study/endoscopic_tissue/docs/handoff-2026-10-30.md)也记录了该判断。

这是新增乘子可能改变接触柔度和组织形态的风险证据。
旧版本之后还有其他修复，旧实验载荷和折痕数不能直接作为当前 HYC 的验收阈值。
当前可允许真实受载形变；应排查新增的非物理锁死、错误粘连和不回弹折痕，而不是强制组织保持初始形状。

## 3. 评估开始前必须明确的内容

填写下面的实验卡。缺少约束定义或实际执行路径时，不进入求解器实现。

```text
Problem:            [tracking / contact residual / joint load response / other]
Reproduction:       [scene, input file, step range]
Observed failure:   [numeric evidence]
Constraint C:       [equation, sign, units, equality or inequality]
Participating DOF:  [tissue nodes, translation, gap, wrist joints]
Existing producer:  [current kernel and multiplier/penalty owner]
Proposed change:    [one local change]
Expected benefit:   [measurable improvement]
Regression metrics: [grip, force, shape, cutting, timing]
Source/DLL/config:  [revision and SHA256]
Decision:           [not needed / collect evidence / local experiment]
```

必须回答：

1. 相同问题是否也可能由姿态绑定、接触代理、单位、导向模式或迭代未收敛引起？
2. 目标是改善角度受力响应，还是消除接触残差？两者应分别立项。
3. 同一物理约束是否已由罚函数、XPBD 乘子、辅助锚点或几何表示处理？
4. 新乘子是否会与既有机制重复施力？若保留两层，必须说明二者处理的不同物理区域或约束。

当前配置中 `grasper_guided=true`、`scissors_guided=false`。
导向对允许运动方向的限制可能影响观测结果；将其记入实验卡，不通过切换导向模式掩盖算法问题。

## 4. Runbook A：冻结基线与执行路径审计

### A1. 保存可重现的基线

记录代码版本、实际加载 DLL 的绝对路径和 SHA256、配置 SHA256、输入 SHA256、GPU、CUDA、Python、
场景、网格、帧时长、子步、材料/接触参数、迭代预算、编译选项及初始化子步数。
区分源码中的实现、已编译 DLL 的实现和实际被调用的分支。

以下命令在 VS Code 的 **CMD 终端**执行，直接使用 Python，不创建或调用 `.cmd` 文件。
输出目录示例使用 `baseline-01`；已有同名目录时换成新的编号，避免覆盖基线。

```cmd
cd /d C:\Simulation_Study

.venv\Scripts\python.exe -B -m HYC.HYC_Genesis_TEST.run --mode smoke --output HYC\verification\lagrange-evaluation\baseline-01\smoke

.venv\Scripts\python.exe -B -m HYC.HYC_Kidney_TEST --headless --output HYC\verification\lagrange-evaluation\baseline-01\kidney

.venv\Scripts\python.exe -B -m HYC.HYCtissue.validate_contact --output HYC\verification\lagrange-evaluation\baseline-01\contact

.venv\Scripts\python.exe -B -m unittest HYC.HYC_External_Driver.test_driver HYC.HYC_External_Driver.test_cli HYC.HYC_External_Driver.test_coupled_driver -v
```

这些命令是之后评估时的操作步骤，**本次编写 runbook 没有重新执行它们**。
不使用截图参数；数值采样在内存中完成，只保存日志和数据。

历史固定相机肾脏结果可作为流程完整性的参考：1,245 用户帧、3,738 原生子步、72 个持续夹持点、
140 个保留核心绑定、2 次断裂。见 [历史摘要](/C:/Simulation_Study/HYC/HYC_Kidney_TEST/results/verification-20261127/summary.json)。
这些数值不应固定成所有候选的唯一正确结果，也不代表临床参数标定或完全切离验证。

### A2. 证明哪些公式正在执行

在独立诊断构建中记录以下信息，不更改原始数学公式：

- `xpbd_substep` 实际分派至哪条路径，进入统一路径和兼容路径的次数。
- 材料、接触、夹持分别由哪个函数计算残差、力、乘子或位置修正。
- 每个乘子的生产者、更新频率、清零位置、使用者和接触/材料编号。
- `d_coupledTool`、`d_bladeBody` 是否仍为唯一实际工具状态。
- 是否仍由 CUDA 独占关节推进；Python 没有额外执行一次 `advance()`。

诊断输出至少生成一张“约束—执行路径—状态所有者”表。
发现已有正确的乘子路径时，优先检查它的收敛和耦合，不直接叠加另一套乘子。

**A 阶段出口：** 基线通过，问题可稳定定位，目标约束及当前实际处理机制已明确。
否则保持基线，结论写为“需要补充诊断证据”。

## 5. Runbook B：选择最小候选模型

### B1. 腕部受力响应的必要模型

对于可受力转动的关节，需要定义实际广义坐标 `q`、速度、转动惯量/质量矩阵、驱动和外力映射。
典型动力学关系为：

$$
M(q)\ddot q+C(q,\dot q)\dot q+g(q)+D\dot q
=\tau_{\mathrm{drive}}+J_c(q)^T f_c.
$$

这里 `J_c` 把关节速度映射为接触点速度；它的转置把接触力映射成关节广义力。
若采用约束乘子，应明确是力形式、冲量形式还是 XPBD 的位置级乘子，再定义对应的广义力。
不能把 `lambda` 数值直接当成牛顿或牛顿米。

至少需要：

- 可信或明确标注为诊断假设的惯性参数；资产中的估计惯量不能自动当作实测值。
- 电机/位置伺服的刚度、阻尼、速度和力矩限制，分开记录目标角与求解后的实际角。
- 接触点 Jacobian、正确的力矩方向及组织与器械两侧的反作用。
- 固定基座/受控基座的边界条件；实际 gap 与控制 Opening 之间的映射。

避免同时把 Opening 角和 gap 当作两个独立动力学自由度，却没有定义二者的几何约束。
如果关节连接已通过减少自由度和正运动学满足，不需要为了连接关系再增加一套独立硬约束。

### B2. 乘子候选的数学要求

一个柔性约束的 XPBD 位置级更新，可在忽略阻尼、限幅和耦合迭代细节时写为：

$$
\Delta\lambda=
\frac{-C-\widetilde\alpha\lambda}
{J M^{-1}J^T+\widetilde\alpha},
\qquad
\Delta q=M^{-1}J^T\Delta\lambda,
\qquad
\widetilde\alpha=\alpha/h^2.
$$

其中 `M` 和 `J` 必须对应实际参与的自由度。引入转轴后，不能只保留组织节点和工具平移的逆质量，
却把转动惯量忽略掉。多个耦合约束应按所选算法求解相应块系统或明确的迭代近似。

对于约定 `C_n >= 0` 表示不穿透的硬法向约束，使用一致的符号约定处理
`lambda_n >= 0` 和 `lambda_n C_n = 0`；不得产生无意的吸引力。
摩擦乘子与法向乘子的单位和投影范围必须一致，例如库仑界 `||lambda_t|| <= mu lambda_n`。

增广拉格朗日的典型形式是 `L_aug = E + lambda^T C + (rho/2)||C||^2`。
若选择此方案，应单独说明不等式投影、`rho` 的更新与上限、停机残差和与原罚项的关系。
“把刚度调得很大”不能代替这些定义。

### B3. 候选顺序

| 候选 | 改动 | 何时尝试 |
| --- | --- | --- |
| B0 | 保持现有实现，只补诊断 | 默认起点 |
| B1 | 腕部动力学与现有接触力的 `J_c^T f_c` 映射，保留接触算法 | 需要关节负载响应，且现有接触力可一致取得 |
| B2 | 将现有接触能量/约束局部扩展至腕部自由度，沿用该路径的求解机制及已有乘子所有者 | 原局部形式适合、需要双向联合求解 |
| B3 | 针对已证实的接触缺陷，实验局部增广拉格朗日 | B0/B1/B2 的诊断仍指向该缺陷，且能保留所需接触柔度 |

B1 可能不需要新增乘子。B2 可扩展现有能量工具块；若实际路径采用乘子，则扩展该乘子的参与自由度，不另建独立接触系统。
B3 对材料和夹持形态的影响应独立评估，不能与腕部动力学同时上线以致无法归因。

**B 阶段出口：** 一个问题、一个候选、一份明确的状态/约束/单位设计。

## 6. Runbook C：实现边界与隔离构建

### C1. 状态、传输与单位

本节是候选实施要求，不表示以下功能已经存在：

1. 通过统一配置和 `cuda_input.py` 传输新增参数，禁止在 Python 和 CUDA 中维护两套数值。
2. 新增实际关节状态和诊断量时，定义 `q_target`、`q_actual`、速度、驱动力矩、接触力矩、约束残差。
3. 若传输结构改变，同步修改版本、结构大小和 ABI 检查。不能只向 Python 结构添加字段。
4. 外部协议继续支持 cm、deg；动力学内部明确统一单位。惯量用 kg·m²、力矩用 N·m、角度用 rad 时，
   应在边界完成转换，不能让厘米几何直接进入以米定义的 Jacobian 或惯量公式。
5. 实际状态在同一个 CUDA 子步中更新，并参与同一步的组织响应；不得回读 Python 后再推进第二次。
6. 渲染读取实际状态，不用目标位姿覆盖求解结果。

### C2. 乘子与接触缓存生命周期

- 保留已有子步清零策略；默认不新增跨帧 warm start。
- 切割、接触编号重建、释放、重置、接触法向或约束类型改变时，明确哪些乘子失效。
- warm start 仅能复用同一物理约束。步长变化后，力形式、冲量形式和 XPBD 位置乘子需要各自的尺度处理。
- 修正限幅时，乘子累计与实际位置/速度修正保持一致，不能只截断位移却继续累积未施加的反力。
- 出现 NaN、非法惯性、错误约束编号或无效分母时停止并保留失败记录，不静默改成另一种模型。

### C3. 隔离候选 DLL

不要把未经验证的候选 DLL 输出到当前 `HYC/HYCtissue/native/bin`。
在已配置 MSVC/CUDA 的终端中，候选可使用独立构建和输出目录：

```cmd
cmake -S HYC/HYCtissue/native -B HYC/verification/lagrange-evaluation/candidate-build -DENDO_BINARY_DIR=C:/Simulation_Study/HYC/verification/lagrange-evaluation/candidate-bin -DCMAKE_BUILD_TYPE=Release
cmake --build HYC/verification/lagrange-evaluation/candidate-build --config Release
```

当前 `CoupledSession` 支持显式选择 DLL：

```python
from HYC.HYCtissue.coupling import CoupledSession

candidate = r"C:\Simulation_Study\HYC\verification\lagrange-evaluation\candidate-bin\LiverCudaSim.dll"
with CoupledSession("kidney", dll_path=candidate) as session:
    frame = session.step({"grasper": {"pitch_deg": 10}, "is_cutting": False})
```

这只是候选加载和短步进示例，不能代替完整夹持/剪切验证。
当前肾脏场景 CLI 没有 `--dll-path` 参数；完整对照前，应在独立评估运行器暴露 DLL 选择，
或使用完整隔离的代码目录运行其默认 DLL，并在报告中记录实际加载路径与哈希。
仅编译候选后运行现有默认 CLI，不能证明测试使用了候选。

## 7. Runbook D：由简单模型到完整场景的对照

### D1. 独立力学检查

| 检查 | 必须证明的内容 |
| --- | --- |
| 无接触单转轴，已知惯量和恒定力矩 | 数值角加速度符合该模型的 `I * qddot = tau`，步长细化误差合理 |
| 单转轴弹簧阻尼伺服 | 无接触响应符合声明的驱动模型，不以逐帧强制角度掩盖误差 |
| 已知接触点与力 | `J_c^T f_c` 方向、力矩臂和单位正确；移动关节轴位置后变化符合几何 |
| 单个软/硬约束 | 残差、柔度与乘子更新符合所选离散方程，不出现无意吸引或双重反力 |
| 关节链连接与开合 | 位姿连接连续，Opening/gap 映射一致，实际角和间隙有限且在合法范围内 |
| 释放和重置 | 失效约束没有残留反力；切割后不会通过缓存重新连接已断组织 |

不要求动力学候选的实际角度逐帧等于旧的指定运动学角度。
应保持输入目标相同，并根据声明的惯量、驱动和负载模型评价实际跟踪误差。

### D2. 完整对照矩阵

按以下顺序运行；失败后先保存失败证据并定位，不继续假定已夹住组织：

1. 现有 Python、ABI、真实 GPU 子步和反馈检查。
2. 固定相机 kidney：夹持、保持、单轴扭动，再到三轴往返扭动。
3. 切割许可关闭：存在接触和载荷，但没有剪切造成的断裂。
4. 切割许可开启：维持真实夹持，完成双刃接触、剪切、退刀。
5. 单独增加释放、切后重置、不同接触位置和允许的极限角测试。

现有固定相机场景不执行提取，也不验证完全切离；第 5 项需另行实现并标注，不能宣称已有场景覆盖。
纯摩擦夹持的验证需独立运行，不能用辅助核心绑定的成功代替它。

初步实验建议 baseline 和 candidate 各至少 5 次，保存所有失败样本；这是发现回归的建议，
不是统计可靠性或临床有效性证明。固定输入、参数、网格、子步、GPU 和材料/接触迭代预算。
仅在关节动力学有意变化时记录该变化；不同时降低材料精度、调大摩擦或增添粘连。

### D3. 需要记录的指标

| 类别 | 指标 | 当前记录能力 |
| --- | --- | --- |
| 执行正确性 | 用户帧、原生子步、时间、错误码、有限值 | 已有 |
| 夹持 | 捕获/保留数量、原始核心绑定、滑移、实际 gap | 数量与 gap 已有；纯摩擦滑移需补独立测量 |
| 腕部 | 目标/实际角、速度、驱动与接触力矩、约束残差 | 控制角已有；动力学实际角、力矩和残差需补 |
| 接触 | 法向/切向反力、压入深度、柔度、约束编号与乘子 | 部分载荷已有；路径和完整约束诊断需补 |
| 组织 | 体积变化、局部应变、折痕、回弹、接触附近位移 | 位移和表面可取得；具体统计需在评估运行器补充 |
| 剪切 | 双刃载荷、断裂增量、实际切割位置、拓扑连通性 | 载荷与断裂已有；完全分离需独立拓扑检查 |
| 性能 | 单步 p50/p95、GPU 核函数、CPU 回读、内存 | 需要固定计时边界并补专项统计 |

新增诊断只能采样，不额外施加物理修正。固定相机可用于实时人工观察；不保存截图或视频。
断裂次数不等于被夹持组织已完全分离，载荷数值也不等于材料已经标定。

## 8. 判定、停止与回退

精确的不变量必须通过：无非有限状态、没有双重推进、时钟一致、合法角/间隙、约束编号有效，
切割许可关闭时没有新增剪切断裂，重置后状态与约束生命周期正确。

其余数值门槛在 A 阶段根据重复基线、模型目标和预算登记；本文件没有虚构已批准的临床或性能阈值。
若目标是降低压入，应同时要求夹持柔度、载荷和组织形态没有超出已登记的允许变化。
若目标是腕部受力响应，应有已知负载实验和可解释的稳态/动态响应，而不只是在画面里转得更慢。

| 结果 | 决策 |
| --- | --- |
| 现有机制已满足目标 | 不新增乘子，保留基线 |
| 问题来自表示、几何、单位或执行路径 | 修复对应问题后重测，不以乘子掩盖 |
| 需要关节力矩响应，但动力学/Jacobian 尚不完整 | 先完成 B1/B2 的力学设计和独立检查 |
| 局部乘子有可重复收益且通过全部约束/形态/剪切检查 | 可提出局部采用方案，并说明兼容和回退路径 |
| 压入减少，但出现额外载荷尖峰、锁死折痕、夹持异常或切割规则变化 | 不采用；保留失败候选和诊断记录 |
| 原始论文、参数或运行证据不足 | 结论为“证据不足”，保持当前默认实现 |

候选默认关闭、DLL 独立加载；不通过单次成功把它改为默认。
回退使用已冻结的 baseline DLL 和配置，不删除老师源码或历史结果；恢复后重跑短全链路确认路径和哈希。

## 9. 评估报告模板

```text
Status:             [design only / experiment / pass / fail / evidence missing]
Problem and C:      [...]
Active solver path: [...]
Baseline revision:  [...]
Candidate revision: [...]
Loaded DLL hashes:  [...]
Config/input hashes:[...]
DOF, mass/inertia:  [...]
Lambda meaning:     [force / impulse / XPBD position multiplier]
Units and lifetime: [...]
Test cases/repeats: [...]
All failure cases:  [...]
Target improvement: [...]
Force/shape/cutting:[...]
Runtime p50/p95:    [...]
Decision:           [keep baseline / collect evidence / local adoption]
Reason and limits:  [...]
Rollback evidence:  [...]
```

**本次评估结论：保留老师已有机制，先审计实际执行路径；不全局叠加乘子。**
如要实现组织反力对三自由度扭动的影响，优先补关节动力学、驱动柔度和接触力矩映射，
再选择复用现有约束、局部扩展乘子或独立增广接触实验。尚未开展新算法实验。

## 10. Runbook E：转动交互的具体实施评估

本节整合 [转动交互优化评估](/C:/Simulation_Study/HYC/docs/rotation_interaction_optimization.md)。以下为设计要求，尚未实施新的惯性/力矩求解。
运动输入统一入口的实施步骤见 [输入整合 Runbook](/C:/Simulation_Study/HYC/docs/input_integration_runbook.md)。其中第 9 节补充外部函数直接接入驱动的评估：同进程优先使用内存命令对象，JSON 是可选适配；控制器采样不替代 CUDA 同子步接触/惯性耦合。
两项改动分阶段验收，先统一输入时不改变物理公式。

### E1. 自由度计数与边界条件

此前评估中的“7 个自由度”是一个可选候选模型的坐标数，按每把器械计数，并不是七个关节，也不是当前已实现的受力自由度。

| 模型 | 独立实际坐标 | 数量与前提 |
| --- | --- | --- |
| 当前统一工具块 | 工具平移 x/y/z、gap | 4；Roll/Pitch/Yaw 为指定运动学，未进入该受力工具块 |
| 真正固定基座的腕部模型 | Roll/Pitch/Yaw、Opening 或 gap | 4；末端位置由 FK 决定，不额外添加独立工具平移 |
| 保留现有柔性平移并增加实际腕部转角 | 整链平移修正 x/y/z、Roll/Pitch/Yaw、gap | 3+3+1=7；仅在明确保留该平移柔度的候选中成立 |
| 固定底座、固定其他轴的单轴诊断 | 一个实际转角；开合可固定 | 1；若同时保留实际 gap，则为 2 |
| 在现有工具块中先启用一个实际转轴 | 三维柔性平移、一个转角、gap | 5；仅用于该渐进扩展方案 |

两瓣对称开合只有一个独立开合坐标；Opening 与 gap 是同一开合运动的两种表示，不能重复计数。
上表是工具局部坐标，不包括组织节点。guided 可能进一步限制平移子空间；一个 7×7 的未投影表示不意味着七个坐标都自由运动。

实施前先选择“固定基座刚性链”还是“保留当前工具/支撑平移柔度”。本 runbook 不预先要求采用七自由度模型。
若保留柔性平移，要明确它是整链/支撑位移还是末端独立位移，并重新推导 FK、Jacobian 与质量矩阵。
独立末端铰点坐标和实际关节角同时出现时，可能隐含底座反向补偿，不能未经推导称为固定基座模型。
第一轮底座旋转仍作为受控输入；不同时引入自由底座转动惯性。

### E2. 目标、参考与实际状态

- q_target：用户目标角。
- q_ref：限速/平滑后的伺服参考，可复用当前限速算法。
- q_actual/qdot_actual：唯一 CUDA 实际关节状态。
- tau_drive/tau_contact/tau_limit：驱动、接触/夹持及限位反力矩。

当前 advanceJoint 更新的是控制角。动力学候选不得再把 q_actual 强制设置成 q_ref。
惯性决定加减速响应；有限力矩与驱动柔度决定负载下的跟踪误差。只增加惯量参数不能自动产生受载停转。
显示、接触、摩擦与剪切读取实际 FK；现有 k_HycFeedback 用控制角重建 actual 的逻辑必须同步调整。
保持关节坐标与 FK 的父子连接，先不为每个渲染部件新增独立刚体连接约束。

### E3. 单轴惯性与有限力矩伺服

先用夹爪 Pitch 单轴做无接触验证，再进入组织接触。使用有来源或明确标注为假设的有效惯量：

$$I\ddot q=\tau_{drive}+\tau_{external},\qquad
\tau_{drive}=\operatorname{sat}(K_p(q_{ref}-q)-K_d\dot q,-\tau_{max},\tau_{max}).$$

常量 I、静止参考和未饱和线性 PD 下，后向欧拉预测可写为：

$$\dot q^*=\frac{I\dot q_n+hK_p(q_{ref}-q_n)}{I+hK_d+h^2K_p},\qquad q^*=q_n+h\dot q^*.$$

力矩饱和、动态参考、重力和多轴耦合需要相应的离散处理，不能直接套用这个未饱和闭式式子。
预测与接触联合求解使用一致的惯性目标/有效惯量；不能在预测中施加一次驱动，接触迭代再施加第二次完整驱动。
实际速度限制若需存在，应定义驱动/制动机制，不能仅截断受力产生的速度。
最终多轴模型应考虑下游部件、质心偏置、反射电机惯量及姿态耦合；独立对角惯量属于需要登记的近似。
器械资产中的通用 effort 限值不能当作实测电机力矩或惯量。

### E4. 接触、夹持与力矩映射

对关节 j 下游的接触点 p，使用当前实际世界轴 a_j 和轴心 o_j：

$$J_{p,j}=a_j\times(p-o_j),\qquad \tau_{contact,j}=\sum_c J_{p_c,j}^T f_{tool,c}.$$

上游部件接触对下游关节的 Jacobian 列为零。Roll/Pitch/Yaw 的轴心和轴向不能统一取末端铰点或初始世界轴。
需保存逐接触见证点、部件归属与有符号力向量，分别记录法向、摩擦、夹持绑定、刀背及腕部贡献，避免重复施力。
不能仅用总合力或两瓣载荷之和计算转矩：一对反向力可合力为零、转矩非零。
单位检查用例：1 N 的垂直力、1 cm 的力矩臂，应产生 0.01 N·m。

当前统一路径已有接触梯度/Hessian 和夹持目标导数，优先在同一子步扩展工具局部块。
令 J_z 为接触相对坐标对工具广义坐标的导数，Gauss–Newton 式局部组装为：

$$g_z\mathrel{+}=J_z^Tg_c,\qquad H_z\mathrel{+}=J_z^TH_cJ_z.$$

若相对坐标为 x_tissue-p_tool，则工具部分 J_z=-J_p；必须核对代码中的 force 是物理力还是能量梯度。
此式是局部近似，不含全部几何二阶项；用有限差分核对 Jacobian，并配合步长、能量和残差检查。
每次实际角修正后更新 FK、接触形状、见证点、法向、切向滑移和夹持目标，必要时刷新 CCD/接触缓存。
组织节点与工具块可在同一子步交替迭代；不要求一次求解全局系统。
禁止读回 Python 再推进实际角；CUDA 中单次延迟反力也需评估刚性夹持下的稳定性。

当前 k_UnifiedReaction 从最终梯度生成 lambdaN/lambdaT，供载荷与后续接触/摩擦逻辑使用，不能据此认定主路径已经采用独立乘子迭代。
局部限位、RCM 或已证实的接触残差需求再选择乘子；转动惯量必须进入相应有效质量项。

### E5. 几何、状态与传输实施边界

1. 第一轮继续以 gap 为唯一实际开合坐标，由实际 gap 推导实际 Opening；暂不重复增加 Opening 惯性。
2. 轴对称杆体胶囊仅靠法向压力通常不能表达绕自身轴的抗扭转；Roll 应区分钳口非轴对称接触、摩擦与核心绑定贡献。
3. 剪刀腕部胶囊不等于渲染的分段关节均有碰撞；先验证钳口转矩，需要腕部碰撞时再增加正确归属的代理。
4. grasper_guided=true 当前是平移引导，不能直接解释成三个转轴锁定。
5. endpoint_payload 会按当前局部链反求底座。固定底座受载实验直接提交关节目标，避免反求底座补偿实际角误差。
6. 独立 HYC_movecontrol 与 HYCtissue 集成版有两份实现和两侧参数头。抽取共享数学/协议核心，同步 Python 配置、CUDA 结构、ABI 和反馈；不互转两套 CoupledTool 指针。
7. 当前 rotate_then_cut.py 阶段末精确到达目标的断言保留用于运动学基线；新增动力学验收衡量实际响应、负载和稳态误差。
8. 原生厘米体系与 SI 转动惯量的坐标、力、Jacobian、梯度/Hessian 和质量尺度一致转换，不只转换一个参数字段。

### E6. 执行顺序与出口

| 顺序 | 工作 | 出口 |
| --- | --- | --- |
| E0 | 冻结基线，明确固定/柔性底座与 guided，记录逐点力矩和路径 | 完成 DOF/状态/单位设计，不预设 7 自由度 |
| E1 | 夹爪单轴无接触惯性、限矩伺服、实际状态和 ABI | 恒力矩、空载阶跃、限幅与步长细化符合模型 |
| E2 | 单轴进入现有接触/夹持工具块 | 受载减速或误差、卸载恢复可解释，无双推进或错误反作用 |
| E3 | 扩展三轴，先夹爪后剪刀，处理实际扫掠与缓存 | 单轴/三轴夹持、纯摩擦独立测试、剪切、释放和重置通过 |
| E4 | 有明确需求时加入局部限位/RCM/接触乘子 | 收益可归因且通过 D 阶段回归 |
| E5 | 优化重复显示、GPU 归约、导数计算与子步回读 | 固定物理预算下测 p50/p95，不提前承诺性能收益 |

新增验收包括合力为零的力偶、轴心偏移、组织/器械两侧响应和驱动功；纯摩擦成功不能由核心绑定成功代替。
每子步元数据回读关系到夹持锁存、CCD 和图失效，消除前先审计其依赖。
候选保持独立 DLL 与显式加载；输入整合和物理候选分开提交、分开验收，保证回归可定位。
