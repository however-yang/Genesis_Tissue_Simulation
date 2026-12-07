# HYC 与老师入口归一化评估

日期：2026-12-06。状态：静态评估与实施设计，归一化代码尚未实现。

配套实施手册：[入口归一化 Runbook](../runbooks/entry_normalization_runbook.md)。

## 1. 目标与结论

这里的“归一化”指统一入口选择、参数来源、控制语义、状态输出、渲染连接与生命周期，不是把数值缩放到 `[0,1]`，也不表示两套物理算法已经相同。

推荐以 **HYC 的输入/控制与耦合会话为组合主流程，老师新版渲染作为可选显示适配，老师原入口保留为独立参考基线**。先实现 HYC 实际状态到老师渲染的连接，再考虑迁移老师新增的器械接触/切割能力。

用户统一负责 HYC、渲染和 UI。模块职责可以拆分，实施顺序不依赖另一位负责人交付，也不要求先确定新的渲染算法。本轮只写文档，不改入口、配置、物理代码、渲染补丁或 DLL。

关键边界：

1. 一个组合运行只拥有一个活动的真实仿真会话、一个权威物理时钟。
2. HYC 组合路径不能再次调用老师 `run.main()`；后者会创建老师自己的 NativeTissue 和动作序列。渲染适配只创建/驱动显示所需对象。
3. 器械网格相同不等于控制指令、接触规律、DLL 或流程结果相同。
4. 真实渲染闭环目前只接通老师路径的灯光倍率，不证明 UI 已控制 HYC。

## 2. 当前入口及实际归属

| 入口 | 当前行为与默认选择 | 物理/状态所有者 | 显示与 UI |
| --- | --- | --- | --- |
| `ExternalMotionDriver(mode="python")` | API 默认是 python；显式调用 input_motion/step，纯运动学 | MotionBridge；无组织会话 | 返回 PythonMotionFrame，可用运动显示 |
| `ExternalMotionDriver(mode="coupled")` | 场景来自显式参数或 config.toml；当前配置默认 kidney | CoupledSession → HYC 集成 DLL | CoupledFrame → CoupledView |
| `python -m HYC.HYC_External_Driver` | CLI 默认 coupled、wall-traction；键盘、JSON、stdin 或显式循环 | HYC 的 CoupledSession | HYC 现有显示；未接入 UI.teacher |
| `python -m HYC.HYC_Kidney_TEST` | coupled/kidney；夹持、扭动、剪切，不执行完整提取 | 一个连续 HYC 会话 | 固定相机，不以完全离断为验收 |
| 老师 `python -m endoscopic_tissue.run` | 从老师包根运行；默认 scissors/wall，kidney-demo 需显式选择 | 老师 NativeTissue、Flow/Sequence | 老师 EndoscopicView、OpenCV、录像 |
| `python -m UI.teacher` | 显式加载 v5 快照；默认 kidney-demo，可 start-paused | 老师 run.main 创建的 NativeTissue | Genesis 面板 + 老师最终内镜图；灯光真实应用 |
| `python -m UI` | 12 项本地渲染草稿、预设、终端反馈 | 没有真实组织会话 | hello_imgui 独立窗口；不读 HYC 正式参数 |

上述 API 与 CLI 默认值并不一致。新组合入口应显式记录 backend、mode、scene、renderer 与配置来源，不将它们合并成一个未经说明的默认值。旧入口保持原语义并作为回退。

当前 HYC 依赖的是 `HYC/teacher_dependencies/endoscopic_tissue/` 中的较早副本；UI.teacher 加载的是 `kidney_ring_excision_v5(1)/kidney_ring_excision_v5/endoscopic_tissue/`，使用私有包名 `_simulation_teacher_snapshot`。两者不是同一份应用代码。

## 3. 已确认的器械与后端差异

| 项目 | HYC 当前实现 | 老师 v5 当前实现 | 归一化影响 |
| --- | --- | --- | --- |
| 可见器械 | Cadiere 8 mm 抓钳、dVRK 179 弯剪 | 同型号 | 可以复用网格，不必先换器械 |
| 网格核对 | 抓钳/腕部 STL 与老师一致；剪刀两片 OBJ 顶点和面一致 | 相同几何记录 | 原文件字节不同须区分换行与几何变化 |
| 控制语义 | 底座位置/四元数 + Roll/Pitch/Yaw/Opening 目标角 | 抓钳铰点/闭合、剪刀末端位置/方向角/闭合 | 两类 action 必须保留独立标签 |
| 时间推进 | HYC 关节在物理子步推进；coupled 路径不调用 Python advance | 序列生成末端命令，原生工具与组织求解 | 只允许主会话推进物理，渲染/控件不得额外 step |
| 腕部动力学 | Roll/Pitch/Yaw 是限速运动学控制；平移/gap 受组织修正 | 末端方向驱动；不能等价解释为 HYC 三轴关节 | 归一化不自动补齐惯性/关节力矩 |
| 接触形状 | 较早的刃背/腕部代理与诊断 | 新版含 `SCISSORS_TIP_TAPER=0.3 cm` 的刀尖楔形及刺穿配套 | 迁移需同时核对原生接触和几何诊断 |
| 刀尖刺穿 | HYC Command、HycCommand 与集成库未接入对应入口 | `scissors_puncture`、`LCS_SetScissorsPuncture` | 不能丢弃字段后称兼容 |
| 拉长细丝剪断 | 当前未接入 | `scissors_threads`、`LCS_SetScissorsThreads` | 独立能力迁移，与普通剪切开关不同 |
| 实际渲染位姿 | CoupledView 读取 `controls[i].actual[0:6]` | EndoscopicView 基于老师 Observation 更新器械 | 新渲染适配必须保留 HYC 实际部件状态 |
| 任务目标 | 夹持、扭动与真实剪切响应 | 环切、底部剥离、离断判定与提取 | 通过 HYC 扭动测试不等于通过老师手术流程 |

2026-12-06 的剪刀文本/几何记录核对：

| 网格 | 两边原始 OBJ 顶点记录数 | 两边三角面记录数 | 记录是否一致 |
| --- | --- | --- | --- |
| tip_179_1.obj | 11,190 | 3,730 | 是 |
| tip_179_2.obj | 11,244 | 3,748 | 是 |

这是原文件记录数，不能当作 trimesh 合并顶点后的数量。逐行文本一致而原始 SHA-256 不同，属于换行等字节格式差异；资产版本还应记录归一化文本或几何哈希。

### 3.1 DLL 基线

| 构建 | 当前路径 | SHA-256 |
| --- | --- | --- |
| HYC 集成 | `HYC/HYCtissue/native/bin/LiverCudaSim.dll` | `6CC2F6C1765D858C15BC3FCAE6540B237DCD891FFAC8EFF601B7601266CE5591` |
| 老师 v5 | `kidney_ring_excision_v5(1)/kidney_ring_excision_v5/endoscopic_tissue/native/bin-scissors/LiverCudaSim.dll` | `55CD068A13C9C36189266C9DEB0253AD34BF377ABE254BD7B246F587D7212DD5` |

源码与 DLL 名称检索显示：HYC 有 `LCS_HYC_Submit` 系列，老师有新版刺穿/细丝接口；当前两个构建不是互相替换的实现。后续 N0 需生成正式导出/ABI 清单，不能只凭文件名或存在某个字符串选择库。哈希用于当前基线识别，不作为未来候选库必须相同的条件。

### 3.2 现有末端转换的含义

`CoupledSession.endpoint_payload()` 根据末端矩阵和当前关节链，求出对应底座矩阵与 opening，然后返回 HYC 底座/开合输入。它不是把老师的 pitch/roll/yaw 直接转换成 HYC 关节角，也不是通用逆运动学求解器。

该转换当前只保留位置、方向、开合和 `scissors_cutting`。老师新版的 `scissors_puncture`/`scissors_threads` 没有传输位置，移植新序列时必须显式拒绝或实现，不允许静默忽略。

## 4. 数据与渲染适配缺口

### 4.1 完成状态与表面类型

HYC 的 NativeTissue/Observation/Surface 来自旧依赖副本，老师显示来自新版。必须做字段适配，不依赖 Python 类名相同或强制改变类身份。

| 字段/数据 | 现状 | 适配规则 |
| --- | --- | --- |
| nodes、neighbors、grip_flags、hinge、gap、scissors | 两边有类似字段 | 核对 shape、dtype、单位、可空语义、生命周期，不仅比较字段名 |
| Observation.readback | 新老师有延迟读回对象，旧 HYC 无该字段 | HYC 发布已完成数据；只有确认完成才标 ready，不能伪造未完成同步对象 |
| Surface.anchor_ids | 新老师支持稳定静止锚点 ID，旧 HYC Surface 无该字段 | 首期可明确为空并走已验证回退；需要缓存/拓扑绑定时补稳定来源，不用当前数组下标假装永久 ID |
| controls[].actual | HYC 给出杆/腕/上下瓣实际矩阵 | 完成老师自身 update 后，应用 HYC 实际部件矩阵，避免被老师末端重建覆盖 |
| MaterialScale、ShapeMatching、细表面绑定 | 新老师 demo 使用额外数据/实现 | 完整场景迁移前核对来源与后端能力；缺失时不能宣称与 kidney-demo 等价 |

渲染适配首期应是明确的静态/低成本显示子集。缺少 display_grid、rest 绑定、anchor ID 或辅助通道时，采用经验证的回退或禁用该显示模式，不能为了出图临时制造材料/锚点数据。

### 4.2 单位与坐标

保持现有控制/原生边界：cm、Y 向上；关节 deg、四元数 xyzw、opening 为两瓣总夹角。显示端用 Genesis m、Z 向上：

```text
position_genesis = 0.01 * (x_native, -z_native, y_native)
```

法线只旋转。矩阵的平移与旋转分别处理，使用现有转换函数并检查父子坐标；不得把 m 再乘 0.01，或对旋转矩阵做长度缩放。

力按实际接口定义记录 N；原生刚度/阻尼和阈值另有单位约定，不因入口统一就整体改为 SI。后续若迁移单位，必须作为独立版本变更。

最终图是 BGR uint8，GUI 在自身上下文转换 RGB。老师返回的深度仍是未畸变针孔图，不能直接当作最终畸变彩色图的对齐深度。frame_id、物理 step、阶段、时间戳、render revision 同帧绑定。

### 4.3 参数与生命周期

- `parameters/config.toml` 继续管理 HYC/器械/场景；`render.toml` 当前只正式支持 teacher-pyrender 的 lighting.gain。不向旧 document.py 直接加未支持的 render 顶层小节。
- 首期 HYC + 老师显示可以复用该渲染配置，但必须另记录 simulation_backend=hyc；现有 backend 字段只选择渲染器，不能据此推断物理后端。
- `HYC/render_contracts.py` 当前只是灯光请求、结果、渲染状态和完成帧；不是通用会话/动作/暂停协议。会话字段扩展需要版本化，不能让 UI 读取私有物理对象。
- 草稿预设 `render-draft` 与真实预设 `teacher-pyrender-lamp` 保持不同来源；HYC 运动输入 JSON、场景配置和外观预设分域，不自动转换或互相覆盖。
- 物理线程推进，主线程拥有 GUI/GL 和渲染服务；暂停确认、单步、重置、停止由组合主机协调。清除 running 事件只表示暂停请求。
- 老师 EndoscopicView.close 调用全局 Genesis 清理；统一主机负责顺序关闭，不让隐藏 UI 面板触发全局销毁。

## 5. 建议的归一化目标

以下是设计，不是现成 API 或可运行新入口。

```mermaid
flowchart TD
    ENTRY[统一组合启动器] --> HOST[单一会话主机与生命周期]
    CFG[集中配置与明确的后端/场景选择] --> HOST
    INPUT[外部函数 / JSON / 未来 UI 运动输入] --> ACTION[带语义标签的动作适配]
    ACTION --> HOST
    HOST --> HYC[HYC CoupledSession 与集成 DLL]
    HYC --> SNAP[完成的组织快照与实际器械矩阵]
    SNAP --> ADAPTER[老师渲染适配：不创建物理会话]
    ADAPTER --> RENDER[老师 EndoscopicView 与后处理]
    UI[现有 UI 控件与连接层] --> SETTINGS[外观请求服务]
    SETTINGS --> RENDER
    RENDER --> FRAME[完成帧与同帧元数据]
    FRAME --> UI
    FRAME --> OUT[OpenCV / 截图 / 录像]
    REF[老师原入口] --> BASE[独立参考运行与对照证据]
```

老师参考入口不和 HYC 在同一次组合运行中推进。建议未来增加 `HYC/runtime/`：纯会话/快照契约、HYC 会话适配、老师显示适配、组合主机；这里只建议职责，具体文件名由实现规模决定。当前 `UI/`、参数目录和共享外观契约保持已有位置。

拟定动作/能力规则：

| 类型 | 规则 |
| --- | --- |
| joint_target | 按 HYC 关节/底座语义，记录角与单位；只能送支持该语义的会话 |
| endpoint_pose | 按老师末端语义，显式选择转换；不把方向角直接当关节角 |
| cutting / puncture / threads | 独立许可/模式；未支持则拒绝，普通剪切不能替代后两者 |
| pause / step / reset / stop | 会话主机操作，返回实际完成状态与 session_id |
| render_settings | 完整当前支持外观集合，在安全帧边界应用，与物理动作分队列 |

快照计划带 session_id、simulation_backend、scene_identity、step/time/native_substeps、完成标志、数据单位/坐标、器械部件矩阵、surface/topology 身份和 physics_config 指纹。新会话或重置更换 session_id；step 只在同一会话内递增，render revision 与物理 step 分开。

## 6. 归一化顺序与暂不合并的部分

1. N0 固定两侧入口、默认值、DLL、网格、参数及状态证据。
2. N1 建立纯会话/动作/快照适配，先不改变物理或正式外观协议。
3. N2 让老师显示消费 HYC 完成状态，先静态位姿/表面、再连续更新。
4. N3 让现有灯光 UI 控制上述 HYC 显示链，验证真实确认和同帧版本。
5. N4 统一暂停/单步/重置/退出与无 UI 运行，不重复推进或泄漏资源。
6. N5 按需要迁移刀尖楔形、刺穿与细丝剪断到 HYC 候选 DLL，逐项独立验收。
7. N6 选择同一个场景与材料/几何基线，再做完整动作流程一致性验证。

暂不因归一化顺带实现关节惯性/力矩、GS/神经渲染、训练器、全局单位迁移或网络服务。不同场景、动作与材料未对齐前，不用图像、剪断次数或运行时间评判哪一流程更好。

## 7. 证据与限制

本轮核对源码、参数、两份 DLL 哈希和 OBJ/STL 记录；没有重新运行两套完整手术，也没有建立新的统一入口。

- [HYC 驱动与输入](../HYC_External_Driver/driver.py)、[CLI 默认选择](../HYC_External_Driver/cli.py)。
- [HYC CoupledSession、HycCommand 与末端转换](../HYCtissue/coupling.py)、[实际部件渲染](../HYCtissue/coupled_view.py)。
- [HYC 关节推进](../HYCtissue/native/vendor/cuda/HYC_movecontrol/joints.cuh)、[现有旋转动力学缺口](rotation_interaction_optimization.md)。
- [旧依赖状态类型](../teacher_dependencies/endoscopic_tissue/native_backend.py)。
- [老师 v5 状态/命令及 DLL 适配](<../../kidney_ring_excision_v5(1)/kidney_ring_excision_v5/endoscopic_tissue/native_backend.py>)、[完整序列与离断判断](<../../kidney_ring_excision_v5(1)/kidney_ring_excision_v5/endoscopic_tissue/scenario.py>)。
- [老师几何处理](<../../kidney_ring_excision_v5(1)/kidney_ring_excision_v5/endoscopic_tissue/instrument_geometry.py>)、[接触求解](<../../kidney_ring_excision_v5(1)/kidney_ring_excision_v5/endoscopic_tissue/native/vendor/cuda/solver/material/unified_vertex.cuh>)。
- [显式老师启动器](../../UI/teacher.py)、[灯光真实接入记录](../../UI/docs/teacher-light-connection-2026-12-06.md)、[材质扩展评估](../../UI/docs/teacher-material-assessment-2026-12-06.md)。

实现过程中发现与此文不一致的新增代码/构建时，先更新差异清单与证据日期，再推进对应 runbook 关卡。
