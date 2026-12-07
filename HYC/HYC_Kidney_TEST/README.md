# 固定相机的肾脏夹持、三轴扭动和剪切测试

本场景复用实际 `kidney` 几何、HYC CUDA/组织耦合和老师的肾脏夹持、剪刀路径。
通过 `ExternalMotionDriver` 创建同一个耦合会话，整个动作过程不重置组织。
当前模型带有外生突起，夹持目标为肾脏外侧突起组织，剪刀剪切牵拉形成的连接部位。

动作顺序：接近 → 闭合夹持 → 牵拉 → Roll ±30° → Pitch ±15° → Yaw ±15° → 回到中位并保持 → 剪切 → 退刀。
每个自由度都执行正向、反向、回到零位的扭动；扭动和剪切时保持夹爪闭合。
本场景不会自动执行老师后续的提取动作，也不检查完全切离。

## 运行

在 VS Code 中选择 `C:\Simulation_Study\.venv\Scripts\python.exe`，打开本目录 `run.py`，
点击 **Run Python File** 即可打开窗口并播放完整流程。

在项目根目录直接使用 Python：

```cmd
cd /d C:\Simulation_Study
.venv\Scripts\python.exe -B -m HYC.HYC_Kidney_TEST
```

其他检查方式：

```cmd
rem 完整过程，不开窗口
.venv\Scripts\python.exe -B -m HYC.HYC_Kidney_TEST --headless

rem 只测试接近、夹持和牵拉
.venv\Scripts\python.exe -B -m HYC.HYC_Kidney_TEST --phase grasp

rem 夹持后进行三个自由度的往返扭动，停止在剪切之前
.venv\Scripts\python.exe -B -m HYC.HYC_Kidney_TEST --phase rotation
```

空格暂停/继续，Esc 或关闭窗口退出；完整动作结束后保留最后画面。
相机固定，不响应相机平移、复位、视角切换或自动跟随。

## 固定相机与输入

相机沿用老师的肾脏场景设置，整个流程保持同一位置、朝向和 FOV：

- 位置：`(-0.026, -0.070, 0.076)` m。
- 观察目标：`(0.003, 0.000, 0.034)` m。
- FOV：43°；Genesis 世界坐标，Z 轴向上。

扭动输入为 `HYC/test_scenarios/twist.json`，可通过 `--rotation-input` 替换；其 `dt_s` 必须匹配组织的固定步长。旧 inputs/twist.json 通过读取接口兼容映射到新文件。
该文件只定义旋转阶段，夹持与剪切由原有肾脏动作序列提供。
不创建 `.cmd` 文件，不保存截图。只保存 `run.log`、`grasping.jsonl`、`rotation.jsonl`、
`cutting.jsonl`（完整流程）和 `summary.json`，默认每次创建新的 `results/kidney-<时间>/`。

## 已验证的实际结果

2026-11-27，完整无窗口测试通过：

- 330 帧夹持、240 帧扭动、675 帧剪切与退刀，共 1,245 帧、3,738 个原生子步，无组织重置。
- 扭动前、中、后的夹持点数均为 72，原有 140 个核心绑定全部保留。
- 三个自由度的正负目标角全部到位；回到中位后继续保持夹持再剪切。
- 扭动期间组织最大位移约 7.21 mm，夹爪最大总载荷约 9.56 N。
- 剪切产生 2 次真实断裂，左右刃最大载荷约 4.09 / 4.44 N。
- 固定相机检查和阶段内存渲染通过；240 帧扭动中，两瓣夹爪尖端均在相机视野内。
- 没有生成图片或 CMD 文件。

旧结果已归档到 [verification-20261127/summary.json](../archive/test-results/HYC_Kidney_TEST/results/verification-20261127/summary.json)。新运行仍写入本目录 results/。断裂计数表示真实剪切响应，未据此判断组织完全切离。
