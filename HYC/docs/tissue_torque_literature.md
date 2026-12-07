# 达芬奇剪刀组织反力矩：Runbook 对应文献

检索日期：2026-12-02（Asia/Shanghai）。通过 Exa 联网检索，并核对重点论文全文、作者稿或出版社/大学记录。

依据：[拉格朗日乘子 Runbook](lagrange_multiplier_runbook.md) 第 5 节 B1/B2、第 6 节 C、第 7 节 D；[转动交互优化评估](rotation_interaction_optimization.md) 第 3–5 节。

## 结论与阅读顺序

本次未检索到一篇同时验证“da Vinci/EndoWrist 剪刀切真实组织、腕部 Roll/Pitch/Yaw 三轴受载动力学、剪刃开合动力学”的完整论文。这是本次检索的范围结论，不代表证明此类论文不存在。

建议组合三类证据：Mahvash 2008 提供剪刀—材料的开合反力矩模型；Zhang 2022 与 Piqué 2019 提供 dVRK 的器械受力、动力学与 Jacobian 联系；Müller 2020 提供含转动惯量的约束耦合公式。Fontanelli 2017 用于动力学辨识，Greenish 2002 用于真实动物组织剪切信号。

| 优先级 | 文献 | 对应 Runbook | 可支持的内容 | 主要边界 |
| --- | --- | --- | --- | --- |
| 1 | Mahvash et al., 2008 | B1；D1/D2 剪切 | 开合角、裂纹位置、刀刃几何与切割力矩 | Metzenbaum 剪刀、薄样条、准静态；没有腕部三轴实验 |
| 2 | Zhang et al., 2022 | B1；C1 状态；D3 诊断 | 六维器械 wrench、开合载荷、腕部/开合传动耦合；器械适配实验包含单极弯剪 | 力估计与传感装置实验；弯剪出现在器械适配实验，不能把全部受力结果归给弯剪切组织 |
| 3 | Piqué et al., 2019 | B1；D1 已知负载 | 电机电流、内部动力学、外部 wrench 与 Jacobian | 外力估计；没有组织切割时的腕部减速或停转验证 |
| 4 | Fontanelli et al., 2017 | B1 惯性/动力学；D1 空载 | dVRK PSM/MTM 的动力学建模与物理可行参数辨识 | 不能直接提供当前 HYC 剪刀的三轴惯量与驱动参数 |
| 5 | Greenish et al., 2002 | B1 接触负载；D2/D3 | 动物组织的手术剪力—位置曲线、组织/剪刀差异、空剪基线 | 手柄测力含握持与剪刀自身摩擦；不能直接当刀刃接触力 |
| 6 | O’Neill et al., 2018 | B1 开合通道；D3 | 远端钳口力矩与角度估计、姿态影响 | 非剪切力学，也不是腕部三轴反力矩测量 |
| 7 | Müller et al., 2020 | B2；C2；D1 单约束 | 转动惯量进入有效质量、刚体角修正、接触/摩擦与刚软耦合 | 图形学方法；非组织材料或 EndoWrist 参数标定 |
| 8 | Macklin et al., 2016 | B2；C2 乘子尺度 | XPBD 柔度、位置级乘子更新及约束力估计 | 可选算法依据；不说明当前统一能量路径必须改为 XPBD |

## 1. Mahvash 2008：最直接的剪切反力矩模型

Mohsen Mahvash, Liming Voo, Diana Kim, Kristin Jeung, Joshua Wainer, Allison M. Okamura. **Modeling the Forces of Cutting With Scissors**. IEEE Transactions on Biomedical Engineering, 55(3), 848–856, 2008.

[DOI: 10.1109/TBME.2007.908069](https://doi.org/10.1109/TBME.2007.908069)；[公开全文 PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC2709828/)。本次已核对全文。

原文第 III 节区分局部变形和断裂。第 III-A 节式 (2) 给出刀刃法向载荷引起的枢轴力矩；第 III-C 节式 (12)、(15) 给出准静态锐利切割的力矩：

\[
\tau=x_c f_n\cos\alpha,
\qquad
\tau_c=-G_c t\frac{dx_c}{d\theta}
=G_c t\frac{\partial\phi/\partial\theta}{\partial\phi/\partial x_c}.
\]

这里将原文断裂韧度符号 `J_c` 改记为 `G_c`，将原文厚度 `h` 改记为 `t`，避免与 Runbook 的接触 Jacobian `J_c` 和子步长 `h` 混淆。`theta` 为两刃开合角，`x_c` 为裂纹前缘相对枢轴的位置，`phi` 为刀刃边缘曲线。力矩正负沿用原文坐标约定；接入 HYC 时需重新检查关节正方向。

第 IV-A 节使用两种尺寸的 Metzenbaum 剪刀，ATI Nano-17 在手柄侧测力，样条宽约 2.3 cm，闭合速度 3°/s，测试时枢轴不平移。第 III-F 节另外讨论沿样品方向移动枢轴的切割，但没有三轴腕部动力学。

第 IV-B 节 Table I 的鸡皮实验参数为：断裂韧度 **2.8 kJ/m²**、局部变形系数 **8 N/mm**、厚度 **1.0 mm**。该 `k` 来自特定材料与刀刃组合的变形测量，受刃口锋利程度影响；它不是通用组织杨氏模量，更不是腕部伺服刚度。鸡皮参数不能直接用作肾脏、脂肪或筋膜参数。

对 Runbook 的用途：为开合/切割通道提供可计算的阻力矩和实验曲线。对腕部的三轴力矩仍需逐接触点的有符号力及实际 Jacobian。单个开合力矩不能唯一恢复刀刃各接触点的三维力，也不能直接复制到 Roll/Pitch/Yaw。

原文还在第 III 节开头及第 IV 节区分空剪摩擦和材料切割力：可以测空剪基线并加入模型。在 HYC 中若接触/断裂机制已经表达同一份阻力，不能再额外叠加该模型的完整力矩。该模型主要预测平均切割力矩，不能完整预测高频断裂波动。

## 2. Zhang 2022：包含达芬奇单极弯剪，区分器械 wrench 与开合载荷

Jintan Zhang, Nural Yilmaz, Ugur Tumerdem, Peter Kazanzides. **Learning Based Estimation of 7 DOF Instrument and Grasping Forces on the da Vinci Research Kit**. International Symposium on Medical Robotics (ISMR), 2022.

[DOI: 10.1109/ISMR48347.2022.9807525](https://doi.org/10.1109/ISMR48347.2022.9807525)；[公开作者稿 PDF](https://par.nsf.gov/servlets/purl/10355441)。本次已核对作者稿。

第 II 节式 (1)–(3) 描述机器人内部动力学、外部关节载荷和 Cartesian wrench 的关系：扣除估计内部动力学后，通过 Jacobian 转换到外部受力。该节还强调必须区分关节空间与电机/传动空间，腕部和开合存在机械耦合。

第 IV-B 节的八种器械适配实验明确包含 **Monopolar Curved Scissors (MCS)**。该实验在体外运动、开合并适配动力学网络。不能因此声称该文验证了 MCS 切真实组织时的六维反力矩。

摘要报告外力、外力矩、夹持力的 RMS 估计误差分别为 **1.4 N、0.04 N·m、0.1 N**。第 IV-C 节另一个开合载荷实验报告 **0.37 N RMSE**，并采用经验比例 **50 m⁻¹** 将预测钳口力矩转换为力。这些值分别来自具体实验；估计误差不是典型组织载荷，也不是电机力矩上限，经验比例不能代替 HYC 的几何 Jacobian。

对 Runbook 的用途：支持分别记录器械外部 wrench、开合广义力和驱动/内部动力学，检查腕部—开合耦合。神经网络估计模型可用于辨识/诊断，不等价于可直接移植的质量矩阵、惯量或伺服刚度。

## 3. Piqué 2019：dVRK 动力学与外部 wrench 的直接联系

Francesco Piqué, Mohamed Nassim Boushaki, Margherita Brancadoro, Elena De Momi, Arianna Menciassi. **Dynamic Modeling of the Da Vinci Research Kit Arm for the Estimation of Interaction Wrench**. International Symposium on Medical Robotics (ISMR), 2019.

[DOI: 10.1109/ISMR.2019.8710210](https://doi.org/10.1109/ISMR.2019.8710210)；[大学论文记录](https://re.public.polimi.it/handle/11311/1099417)。本次核对论文摘要与记录；该记录中的会议 PDF 为受限访问。

[同作者同题硕士论文 PDF，2017–2018 学年](https://www.politesi.polimi.it/retrieve/a81cb05d-2925-616b-e053-1605fe0a889a/Pique_Tesi_Apr2.pdf)提供更完整的方法说明。以下公式编号属于硕士论文，不冒充会议论文编号：第 3 章式 (3.5) 为 `tau_ext = tau - tau_hat`；式 (3.6) 为 `w = (J^T)^+ tau_ext`，使用 Moore–Penrose 伪逆。

会议摘要确认：用电机电流得到关节力矩，减去机器人内部动力学，再经 Jacobian 转换为接触力/力矩，与 ATI Mini45 六轴传感器比较。

对 Runbook B1 的意义：外部受力映射为关节广义力，与 `tau_contact = J_contact^T f_tool` 一致；用于检查符号、参考点与负载诊断。论文的“由关节力矩估计 wrench”是观测问题，HYC 的“给定接触力推进实际关节角”是正向动力学问题。两者有关联，但前者不自动证明后者的减速、跟踪误差或停转行为。

## 4. Fontanelli 2017：物理可行的 dVRK 动力学辨识

Giuseppe Andrea Fontanelli, Fanny Ficuciello, Luigi Villani, Bruno Siciliano. **Modelling and identification of the da Vinci Research Kit robotic arms**. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 1464–1469, 2017.

[DOI: 10.1109/IROS.2017.8205948](https://doi.org/10.1109/IROS.2017.8205948)；[作者稿 PDF](http://wpage.unina.it/giuseppeandrea.fontanelli/papers/IROS2017-identification.pdf)；[大学记录](https://iris.unina.it/handle/11588/712146)。本次核对作者稿检索内容与大学记录。

第 III 节式 (4)、(5) 将机器人动力学写成参数线性回归 `tau = Y delta` 及约简形式 `tau = Y_r beta`。采用线性矩阵不等式（LMI）的约束辨识，使参数具有物理可行性，并用激励轨迹和测得的力矩验证 PSM/MTM 模型。

对 Runbook B1 的用途：制定惯性、摩擦、驱动负载的辨识方法，而不是从器械资产的通用 effort 限值推定真实力矩。辨识的基参数不一定逐项对应每个 CAD 部件的独立惯量；dVRK 整臂参数也不能直接作为 HYC 固定基座腕部参数。

原文讨论拉索驱动中的弹性、回差及非线性摩擦等未建模因素。它不提供当前 HYC 剪刀可直接采用的一套 `I/Kp/Kd/tau_max`。

## 5. Greenish 2002：真实动物组织的手术剪测力

Stephanie Greenish, Vincent Hayward, Vanessa Chial, Allison M. Okamura, Thomas Steffen. **Measurement, Analysis, and Display of Haptic Signals During Surgical Cutting**. Presence: Teleoperators and Virtual Environments, 11(6), 626–651, 2002.

[DOI: 10.1162/105474602321050749](https://doi.org/10.1162/105474602321050749)；[作者 PDF](https://cim.mcgill.ca/~haptic/pub/SG-ET-AL-PRES-02.pdf)。本次已核对作者 PDF 的文本。

使用带测量装置的 Mayo、Metzenbaum、Iris 手术剪，切割羊和大鼠的皮肤、肌肉、肝、筋膜、肌腱等组织。记录手柄处力与开合位置；Table 1 同时列出空剪（blank）及不同组织的平均力曲线最大值。第 4.2 节讨论握持方式、空剪摩擦与组织接触对信号的影响；第 4.3–4.4 节讨论频率和组织差异，所测信号的主要频率成分低于约 4–5 Hz。

对 Runbook D 的用途：设计空剪基线、材料差异、开合角—载荷曲线、方向与速度对照。手柄力是经过机构传递后的测量量，含剪刀自身摩擦和握持效应。必须结合力臂、传动关系和空剪基线解释，不能直接把 Table 1 的力当刀刃法向力或腕部力矩。

这项工作没有 EndoWrist 腕部，也没有肾脏剪切的三轴动力学标定。低频信号观察不意味着当前切割算法可以忽略接触突变或断裂能。

## 6. O’Neill 2018：开合远端力矩和角度估计

John J. O’Neill, Trevor K. Stephens, Timothy M. Kowalewski. **Evaluation of Torque Measurement Surrogates as Applied to Grip Torque and Jaw Angle Estimation of Robotic Surgical Tools**. IEEE Robotics and Automation Letters, 3(4), 3027–3034, 2018.

[DOI: 10.1109/LRA.2018.2849862](https://doi.org/10.1109/LRA.2018.2849862)；[作者 PDF](https://mrd.umn.edu/sites/mrd.umn.edu/files/2020-10/ONeill2018EvaluationTorqueMeasurements.pdf)。本次核对作者稿检索内容与大学出版记录。

比较测得电流、指令电流及 gearbox differential 等近端力矩代理，估计远端 jaw torque 和 jaw angle。摘要给出角度 RMSE **0.37°**、远端力矩 RMSE **4.42 mN·m**；不同方法与姿态实验有不同结果，不能把该误差当器械实际负载范围。

对 Runbook 的用途：支持开合通道的独立负载/实际角诊断，并提醒姿态与传动影响。它是 grip/jaw 的状态估计，不能提供组织切割断裂模型，也不能直接给 Roll/Pitch/Yaw 三轴组织反力矩。

## 7. Müller 2020：转动惯量必须进入接触有效质量

Matthias Müller, Miles Macklin, Nuttapong Chentanez, Stefan Jeschke, Tae-Yong Kim. **Detailed Rigid Body Simulation with Extended Position Based Dynamics**. Computer Graphics Forum, 39(8), 101–112, 2020.

[DOI: 10.1111/cgf.14105](https://doi.org/10.1111/cgf.14105)；[作者 PDF](https://matthias-research.github.io/pages/publications/PBDBodies.pdf)；[Eurographics 出版记录](https://diglib.eg.org/items/114b20b0-8543-4c54-bd04-42ee60c71946)。本次核对作者稿公式与出版记录。

第 3.2 节 Algorithm 2 给出刚体位置、姿态、线速度和角速度的推进。第 3.3.1 节式 (2)、(3) 给出点接触沿法向的广义逆质量：

\[
w=\frac{1}{m}+(r\times n)^T I^{-1}(r\times n).
\]

式 (4)–(9) 同时修正质心位置和姿态，包含约束乘子、力矩臂与逆惯量。第 3.5 节讨论接触和摩擦；附录 A 从冲量与角速度关系推导有效质量。原文指出，惯量张量取决于实际姿态，可通过把量转换到刚体静止坐标系进行计算。

对 Runbook B2 的用途：明确证明只在分母加入平移逆质量、不加入转动惯量不足以得到正确的受力转动。对 HYC 关节链应推导关节坐标下的 `J M^-1 J^T`；不能把自由刚体的 `I^-1` 更新公式原封不动套给相互连接的三个腕部转轴。

该论文也讨论刚软耦合所需的核心操作，但没有组织断裂、达芬奇传动或伺服参数。它支持可选 XPBD 扩展的数学要求，不决定 HYC 现有能量块必须更换求解器。

## 8. Macklin 2016：Runbook B2 的 XPBD 更新式来源

Miles Macklin, Matthias Müller, Nuttapong Chentanez. **XPBD: Position-Based Simulation of Compliant Constrained Dynamics**. Motion in Games (MiG), 2016.

[DOI: 10.1145/2994258.2994272](https://doi.org/10.1145/2994258.2994272)；[作者 PDF](https://mmacklin.com/xpbd.pdf)。本次核对作者稿检索内容。

第 4 节从隐式位置级离散推导柔性约束；第 4.1 节式 (18) 是 Runbook B2 的单约束乘子更新式来源：

\[
\Delta\lambda=\frac{-C-\widetilde\alpha\lambda}{J M^{-1}J^T+\widetilde\alpha},
\qquad\widetilde\alpha=\alpha/h^2.
\]

该公式与位置修正 `Delta q = M^-1 J^T Delta lambda` 配套。按原论文位置级离散约定，约束的广义力需通过 `J^T lambda/h^2` 恢复；这一转换只适用于该约定，不是 HYC 所有名为 lambda 的变量的通用解释。

对 Runbook C2/D1 的用途：定义步长、柔度、乘子更新与失效策略，并验证力/冲量/位置级乘子的尺度。论文提供约束力估计，但迭代误差仍需验证；算法名称不能替代 HYC 实际执行路径审计。

## 与 HYC 实施及验证的对应

1. **B1：先定义动力学。** 按固定基座/受控边界明确实际关节坐标、质量矩阵和有限驱动力矩；Fontanelli/Piqué 支持辨识与诊断方法。所选文献没有给出可直接采用的 HYC 三轴 `I/Kp/Kd/tau_max`，这些量仍需辨识或明确标记为实验假设。
2. **逐点组织反力矩。** 对关节下游的实际接触点使用 `J_p,j = a_j cross (p-o_j)`，以有符号器械侧接触力累加 `tau_j = sum J_p,j^T f_tool`。必须保留部件、轴心和力矩臂；总合力不足以表达力偶。
3. **开合状态一致。** Mahvash 的力矩是开合通道的量。当前 Runbook 优先保留 gap 作为唯一实际开合自由度；若换成开合角，需转换质量、驱动和接触广义力。不能在独立 gap 惯性之外无约束地再增加独立 Opening 惯性。
4. **B2 仅为候选。** Müller/XPBD 支持含转动自由度的约束扩展。当前统一能量块可继续采用自身梯度/Hessian 与关节 Jacobian 扩展；这份文献清单不构成新增全局乘子的理由。
5. **剪切负载只计算一次。** 明确现有接触、摩擦、夹持绑定、断裂分别产生什么负载，再决定 Mahvash 模型用于独立标定还是用于新增机制。总开合力矩不能重复作为接触力与额外切割力矩施加。
6. **D 阶段先做可解释实验。** 无接触恒力矩/阶跃；已知作用点与力；合力为零的力偶；空剪与材料剪切；单轴受载后卸载；再到三轴和切割。记录目标/实际角、驱动/接触力矩、角速度、实际 gap、滑移与切割增量。Zhang/O’Neill 的估计误差只能作测量方法参考，不能直接成为 HYC 验收阈值。

本次交付为文献检索与模型对应说明，未修改求解器、Runbook、参数或 DLL，未开展新的动力学实验。
