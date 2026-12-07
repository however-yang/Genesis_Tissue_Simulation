# HYC 与老师主流程归一化 Runbook

日期：2026-12-06。状态：待实施；本次仅完成评估与文档，不创建新入口、不编译候选 DLL、不运行验收。

必读：[差异与目标架构评估](../docs/entry_normalization_assessment.md)、[HYC 运动调用链](../docs/motion_call_chain.md)、[老师灯光接入记录](../../UI/docs/teacher-light-connection-2026-12-06.md)。

## 1. 交付目标和阶段边界

目标是让 **HYC 输入与物理会话 → 完成状态 → 老师渲染 → 现有 UI/输出** 成为一条可选择、可验证、可回退的组合流程。老师原运行路径保留为参考，不作为 HYC 路径里另一个推进器。

归一化分为显示/接口归一化和器械算法对齐。前者可先完成；后者涉及 HYC 候选 DLL、接触/切割规则与动作序列，分别验收。不能以完成前者宣称完全复现老师 v5。

用户统一负责各模块。默认按现有物理线程、主线程 GUI/GL 的安排接入；不因为职责分层而新建进程/网络服务。新渲染算法和关节动力学不属于本 runbook 的必做项。

## 2. 既有边界与拟修改位置

| 位置 | 既有行为 | 本次归一化的拟议职责 |
| --- | --- | --- |
| HYC/HYC_External_Driver | 输入暂存/显式 step；python 与 coupled 分支 | 保持原 API；组合主机显式选择 mode/scene |
| HYC/HYCtissue/coupling.py | HYC 集成会话、ABI、实际器械与组织反馈 | 保持唯一物理所有者，导出完成快照 |
| HYC/HYCtissue/coupled_view.py | 旧显示与 HYC 实际部件矩阵 | 保留回退；作为新显示适配的部件映射依据 |
| HYC/runtime/（拟新增） | 当前无统一运行主机 | 纯会话/动作/快照契约、会话适配、显示适配、主机调度 |
| 老师 EndoscopicView/细表面模块 | 使用新版状态、绑定、渲染补丁 | 按明确快照适配显示；不创建/推进老师 NativeTissue |
| HYC/render_contracts.py | 灯光外观请求/结果/状态/帧 | 复用；新增会话身份等字段须版本化，不变成原生结构 |
| UI/services/render_connection.py、UI/teacher_panel.py | 老师灯光真实闭环 | 保留原入口；通过公共服务接新组合主机 |
| HYC/senario_control/parameters | config.toml 与正式渲染配置分域 | 继续单一来源，增加后端/场景来源记录与能力描述 |
| HYC/HYCtissue/native/vendor | 较早工具接触 + HYC 运动集成 | N5 按需迁移老师工具能力，保留 HYC 接口和原库 |

`HYC/runtime/`、下文统一启动器、会话/动作/快照接口和诊断文件均为规划。当前没有 `UI --backend hyc` 等新选项，不在文档中把它们当作可运行命令。

## 3. 共同约束

1. 一个组合运行仅有一个活动真实会话和一个物理时钟。HYC 路径不调用老师 run.main、Flow.run 或独立 step_live。
2. Python 模式没有组织物理，不伪造组织快照；coupled 模式不同时执行 Python 关节 advance。
3. 动作带语义标签：joint_target 与 endpoint_pose 分开；未知字段、范围错误、不支持的 puncture/threads 在物理推进前拒绝。
4. submit/input_motion 表示暂存；step 表示推进；外观确认表示真正应用；图像完成表示可读帧。不能合并这些状态。
5. UI 不直接导入物理数组、DLL、渲染器私有对象或原生控制结构。服务只暴露纯请求、状态和完成帧。
6. 原生控制保持 cm/Y-up、deg、xyzw；显示转换只在明确边界做一次。默认不改变既有刚度/阻尼单位。
7. 配置、预设和动态输入分域；不把未知 render 小节放进旧 config.toml，不把草稿预设自动当生产配置。
8. 原版 DLL、五文件渲染补丁、默认材质、旧入口和历史结果保留。候选代码/构建/输出可独立回退。

## 4. N0：建立两侧基线清单

### 操作

- 记录工作区版本与已有改动、解释器、GPU/驱动、Torch/CUDA、Genesis 加载路径及原生架构。历史包元数据不代替当前环境验证。
- 对每个入口记录 mode、scene、参数路径、DLL、相机、动作来源、输出策略。API 默认 python 与 CLI 默认 coupled 的区别必须可见。
- 保存 HYC 和老师 DLL 哈希、正式导出清单、结构版本/大小及相关功能名单。HYC HycCommand 当前 48 字节，HycFeedback 1840 字节，SceneInput 当前 948 字节；实际加载时重新校验。
- 保存器械 STL/OBJ 字节哈希和归一化文本/几何记录，区分换行差异。尺寸、杆长、夹口间隙、腕部原点和碰撞代理分别记录。
- 分别保存 HYC kidney 和老师 kidney-demo 的几何/材料/锚定/网格间距/FOV、动作及初始化子步，不将名称相近视为同一场景。

### 基线检查模板

以下为现有入口的后续检查命令，本轮未执行。HYC 与老师在不同运行中检查；输出目录须全新且不要覆盖原基线。

```powershell
Set-Location -LiteralPath 'C:/Simulation_Study'
# 纯草稿日志；不证明真实外观应用
& '.\.venv\Scripts\python.exe' -B -m UI --render-log
# HYC 真实耦合短跑；不是完整夹持/切离验收
& '.\.venv\Scripts\python.exe' -B -m HYC.HYC_External_Driver --mode coupled --scene kidney --headless --steps 3
# 老师当前灯光连接检查
& '.\.venv\Scripts\python.exe' -B -m unittest discover -s UI/tests -v
# 老师固定初始状态 GUI 灯光验收；不是运行中暂停或完整手术
& '.\.venv\Scripts\python.exe' -B -m UI.tests.teacher_light_workflow --scene kidney-demo --start-paused --steps 1 --width 640 --height 480 --output UI/outputs/normalization-teacher-lamp-new
```

启动真实 GPU/GUI 前确认环境；不盲目安装新依赖。上述命令不是新统一入口，也不能把 tests 通过当作 HYC 渲染已经接通。

### 通过条件

入口/参数/DLL/场景身份可区分，当前 HYC 与老师短跑分别有结果和限制说明。若环境失败，只记录具体失败，仍可进行不依赖 GPU 的 N1 纯数据工作；不宣称真实基线通过。

## 5. N1：纯会话、动作与快照适配

### 操作

1. 定义纯数据层，不导入 GUI、Genesis、Torch、DLL；核对 HYC 父包和旧名转发的导入副作用。
2. 定义会话身份与状态：session_id、simulation_backend、mode、scene_identity、run_state、user step、time_s、native_substeps、配置指纹和能力。
3. 定义带类型的动作 envelope：request_id、session_id、joint_target/endpoint_pose、底座/角度单位、独立 cutting/puncture/threads 标记。切换语义必须显式选择适配器。
4. 复用 HYC input_motion/step，不引入第二套关节推进。旧老师末端转换只负责已有底座/opening 语义，不冒充 IK 或直接关节角映射。
5. 定义完成快照：组织/器械同一 step，readiness、单位/坐标、surface 的数组与可选稳定身份、controls 实际矩阵。当前 HYC 缺少 readback/anchor_ids，显式表示缺失和能力，不复制数组下标为永久 ID。
6. 当前帧不可变或受控复制；禁止 UI/渲染在求解器覆盖数组时读取。模拟数据明确标为 fixture，不写成生产完成状态。

### 必要检查

- 非法动作整份拒绝且 user step/native_substeps 不增长，待处理有效输入不损坏。
- joint_target/endpoint_pose 分别转换正确；字段名相似不造成角度语义混淆。
- unsupported puncture/threads 明确报错，不静默退化成 cutting。
- 单位/四元数/总开角及矩阵坐标转换有可观察例子；使用当前几何和校验限制，不凭空发明物理边界。
- 新 session/reset 后旧请求、旧帧被拒绝；初始化原生子步与用户 step=0 分开。

### 通过条件

纯适配检查通过，旧 HYC 输入/输出仍兼容。此时没有真实老师显示，不能标为 N2/N3 完成。

## 6. N2：老师渲染消费 HYC 实际状态

### 操作

1. 创建 HYC 会话、取得已完成初始帧，然后创建仅显示的老师适配。显式加载新版显示命名空间；不调用老师 main 或创建第二个 NativeTissue。
2. 核对旧 HYC Surface/Observation 到新版字段的转换：shape/dtype/可空/readiness、readback=None 的完成语义、anchor_ids 缺失回退、rest/材料分类/细表面绑定来源。
3. 老师 demo 模式需要额外 display_grid、材料与绑定。首期选择可验证的显示子集；条件不具备时明确禁用或回退，不用伪数据构造完整 kidney-demo。
4. 先更新组织表面，再逐个放置 HYC `controls[].actual` 的杆、Roll/Pitch/Yaw、上下瓣。保留 CoupledView 的原点偏移映射，防止老师 update 重新覆盖这些矩阵。
5. 从实例/渲染上下文初始化灯光基线和相机；保持辅助目标补丁、HDR/光学/镜头链，不重复 gamma 或坐标缩放。
6. 完成帧只走一条最终输出链，供 GUI、OpenCV 和录像使用。图像标签绑定 issue 时的 session/step/渲染配置，不读取下一物理状态的标签。

### 验收样例

- 固定同一 HYC 完成状态，核对六部件矩阵、两瓣尖端、实际 gap 和组织表面位置；与现有 CoupledView 使用同样坐标/相机进行对照。
- 一次底座移动、一次 wrist 单轴转动、一次 opening：显示读取 actual，不读取 target/commanded 替代实际值。
- 连续少量物理帧、第一次剪切后的表面更新无越界；拓扑改变时重建身份/绑定，旧 primitive/数组索引不跨重建假装稳定。
- GUI 关闭时不能先释放仍被物理/渲染使用的资源；无 GUI 时可独立输出最终帧。

### 通过条件

同一 HYC 会话的实际状态在老师显示中正确呈现；没有第二个物理时钟。静态显示通过与动态/切面通过分开记录。旧 HYC 显示和老师参考入口仍可运行。

## 7. N3：复用现有 UI 的灯光闭环

### 操作

- 让现有 RenderConnection/ParameterPanel 连接公共渲染服务，UI 不再依靠私有老师运行对象。
- 正式灯光值仍从集中 render.toml 读取。backend=teacher-pyrender 表示显示后端；另记录 simulation_backend=hyc、session_id、scene_identity，不修改字段含义来假装物理后端相同。
- 复用 collect → 实际应用 → issue 的安全顺序；灯光从冻结基线乘 gain。成功回复代表实际更新，完成帧带完整同帧元数据。
- 当前 HYC/render_contracts.py 不含会话/暂停/控制协议，必要扩展升级 schema/契约及两侧适配；不能偷偷增加 UI 私有物理依赖。
- 丢弃过期预览，只保留最新完成帧。GUI 在自身有效 GL 上下文上传 BGR→RGB 并释放纹理。

### 通过条件

在固定 HYC 状态执行 50 次灯光实际应用：step、顶点与切割计数不变，gain/灯强/确认/revision 一致；GUI 纹理和最终 BGR 转 RGB 的尺寸/方向/像素一致；拒绝/断连保留上次有效配置。

这是 HYC 状态下的新验收，不能直接引用老师 step=0 的旧 50 次测试作为通过证据。全流程与其他外观项仍未验收。外观先保持灯光范围，材质扩展另遵循[材质评估](../../UI/docs/teacher-material-assessment-2026-12-06.md)。

## 8. N4：单一时钟与生命周期

1. 统一主机处理 pause/resume/step/reset/stop，GUI 回调只提交可靠控制命令。外观请求可合并最新值，控制命令不能被滑块节流丢弃。
2. 物理线程到达安全边界并发布最后完整状态后才确认暂停；暂停同状态可重绘，继续后时钟不补播暂停时间。
3. 单步明确为一个用户物理帧及配置的 substeps；不同时调用 input_motion→step 与 step(payload) 造成两次推进。
4. reset 由主机停止旧会话、清理资源、重建新会话；更换 session_id，旧队列/快照/纹理失效。不能调用 Genesis 原生场景重建替代 NativeTissue 重建。
5. 关闭自定义面板仅释放其订阅/纹理。退出完整程序或关闭 viewer 按明确策略停止会话、等待物理线程、完成输出，再做全局 Genesis 清理。
6. 物理开始后失败不可重复回放已执行子步；按现有 CoupledSession 故障停止规则处理。可回退的参数失败不停止物理；两种失败分别反馈。

通过条件：运行中暂停真实确认；单步计数准确；reset 无旧帧/请求污染；隐藏面板、正常停止、直接关闭窗口、初始化失败和运行异常均有独立记录。无 UI 模式正常，不积压录像或预览。

## 9. N5：按需迁移新版工具能力

本阶段不在 N2/N3 里隐式实施，也不直接换用老师 DLL 覆盖 HYC 库。

### 顺序与改动

1. 对照老师与 HYC 的 unified_vertex、工具状态、cut.cu、xpbd_solver、plugin_api、几何诊断及 Python 命令，列出依赖字段和调用顺序。
2. 先迁移刀尖渐薄/刃背接触，保持 HYC 平移/gap 耦合、运动学腕部和实际姿态来源不变；同步 scissors_body_depths 的诊断形状。
3. 接入 puncture：明确 per-blade 状态、力/行程/lead 单位、每子步的更新顺序、启用/关闭/重置行为与回读。
4. 接入 threads：保持普通剪切、刺穿与细丝模式独立；仅在对应剥离闭合阶段启用，不在所有 cutting=true 时自动开启。
5. 扩展 HYC 目标/设置及 ABI，版本/结构大小同步更新 C/CUDA、ctypes、输入校验和回读。旧应用/新 DLL 不匹配时初始化即拒绝，不猜测结构布局。
6. 候选同时保留 LCS_HYC 系列和新增工具能力。老师完整场景依赖的 MaterialScale、ShapeMatching 等不包含在工具迁移自动承诺中。

### 候选构建模板

只在源码迁移完成、工具链验证后使用；本轮未执行。当前 CMake 提供 ENDO_BINARY_DIR，默认写 native/bin，因此仅改变 build 目录不足以保护原 DLL。

```powershell
Set-Location -LiteralPath 'C:/Simulation_Study'
cmake -S HYC/HYCtissue/native -B HYC/verification/entry-normalization/candidate-build -DENDO_BINARY_DIR=C:/Simulation_Study/HYC/verification/entry-normalization/candidate-bin
cmake --build HYC/verification/entry-normalization/candidate-build --config Release
```

当前目标 CUDA_ARCHITECTURES 显式为 120，实施时按实际 GPU 核对；不要假设通用 CMAKE_CUDA_ARCHITECTURES 参数能覆盖目标属性。候选输出路径解析后必须在本任务目录内。

当前 ExternalMotionDriver/CLI 没有通用候选 `--dll` 选项。CoupledSession 已有 dll_path，可通过独立检查器显式选择候选库；要暴露到统一入口时正式加选项并校验，不移动/覆盖默认 DLL。每次运行记录实际加载路径、SHA、ABI 与能力。

### 验收矩阵

| 场景/状态 | 必须验证 |
| --- | --- |
| 空载开合/转动/平移 | HYC ABI、FK、实际 gap 与旧模式无退化，不新增伪关节动力学 |
| 原有夹持/牵拉/扭动 | 夹持保持、实际位姿/载荷可比，旧输入可运行 |
| 普通剪切 | 起切载荷/闭合行程规则、真实扫掠与拓扑，禁用新模式时保持既有语义 |
| 刀尖压入/刺穿 | 低于阈值只压入，达到条件才刺穿；有同状态对照与逐刃反馈 |
| 拉长连杆/细丝 | 仅启用新模式并满足剪切规则时断开；关闭时不误断，碎片归属正确 |
| 停止/重置/错误输入 | 新模式状态清理，不残留上一会话 puncture/threads 标记 |

通过条件：每项有独立数值/可视化证据，HYC 接口和旧模式回归通过。短跑、图像好看或断裂计数大于零不能作为完整剥离成功。

## 10. N6：同场景与完整流程对齐

这是需要用户指定的后续完整复现范围；默认 kidney 与 kidney-demo 不能直接做结果 A/B。

- 先选定场景包并对齐几何、网格、密度/材料、固定边界、抓钳参数、刀具尺寸、刀轨迹、相机、灯光和采样频率。
- 新版老师 demo 的每节点材料、ShapeMatching、静止锚点及细表面绑定逐项核对支持，缺项不得用默认常量补出“同场景”。
- 迁移老师动作要保持 endpoint/joint 语义；puncture/threads 与新能力一致，不把老师方向角直接当 HYC wrist 角。
- 比较同一物理时间/阶段的组织、实际工具、载荷、切割、拓扑与性能，物理更新 FPS 和录像编码 FPS 分开。
- 完整环切/剥离以实际肿瘤连接、离断、夹持保持和提出视野为依据；不能把 HYC 扭动测试 passed、老师短跑 partial 或某次剪断计数当等价证据。

通过条件：选择的完整任务达到约定结果，并有原版、组合版与候选算法的来源/配置记录。未实现腕部受载动力学或新渲染算法时仍明确标注。

## 11. 交付、状态与回退

每个阶段交付：变更文件、实际命令、入口/后端/scene/config/DLL 身份、schema/ABI、检查结果、性能范围、失败与限制。建议记录到 `HYC/verification/entry-normalization/` 的独立子目录；下列文件名是拟议产物，不是现有结果。

```text
entry-normalization/<run-id>/
  inventory.json          源码、配置、网格、DLL、环境与加载路径
  capabilities.json       本次后端实际能力与不支持原因
  checks.json             阶段、检查条件、状态、证据位置
  frame-metadata.jsonl    session/step/topology/render revision
  logs/                   初始化、物理、渲染、请求和退出记录
```

完成状态分别写“文档设计”“纯适配通过”“HYC 静态显示通过”“HYC 灯光闭环通过”“生命周期通过”“候选工具能力通过”“完整流程通过”。不得把某一阶段完成统一写为“归一化全部完成”。

回退：停止新组合会话 → 禁用新适配/入口 → 使用旧 HYC CoupledView 或原老师 UI.teacher → 恢复指定配置/二进制引用。保留候选与失败证据；不删除工作目录、覆盖基线、升级全部依赖或把两份同名包混入 sys.path。

## 12. 实施任务模板

> 按入口归一化评估和本 runbook 完成指定 N 阶段。以 HYC 输入/耦合会话为组合主流程，老师渲染只消费完成状态，不创建第二物理会话。集中配置、动作语义、单位、实际工具矩阵、同帧版本和生命周期保持明确；保留原入口、DLL 和补丁。只实施指定阶段，提供实际命令与证据，不用旧老师灯光测试代替 HYC 新接入验收，不提前开展关节动力学或新渲染算法。
