# HYC JSON 测试场景

8 份现用场景已集中到本目录，JSON 字节内容和原步长保持不变。旧位置通过 HYC 读取接口兼容映射到本目录。
迁移记录见 [relocation_manifest.csv](/C:/Simulation_Study/HYC/test_scenarios/relocation_manifest.csv)。

运行链路：命令行选择场景 → load_sequence 全量预检 → 每阶段 input_motion(driver, input) → driver.step()。
只读取一次场景文件，不将每帧内存命令再编码为 JSON。默认不写结果文件或截图。

## 场景列表

| --case | 文件 | 原 dt_s | 总用户帧 | 内容 |
| --- | --- | --- | ---: | --- |
| sample | sample_inputs.json | 1/60 s | 180 | 双器械移动、关节、开合和切割许可 |
| external-scene | external_scene_inputs.json | 1/60 s | 420 | 测试台布局、世界平移/旋转、腕部和开合 |
| external-motion | example_motion.json | 1/30 s | 120 | Roll/Pitch/Yaw 与返回 |
| smoke | smoke.json | 1/30 s | 3 | 双器械短链路输入 |
| rotation | rotation.json | 1/30 s | 180 | 三轴旋转与回零 |
| grasped-rotation | grasped_rotation.json | 1/30 s | 120 | 小幅夹持转动目标轨迹 |
| grasped-rotation-large | grasped_rotation_large.json | 1/30 s | 240 | 大幅夹持转动目标轨迹 |
| kidney-twist | twist.json | 1/30 s | 240 | 肾脏三轴往返扭动目标轨迹 |

## 通过统一输入函数回放全部 JSON

在 VS Code 的 CMD 终端执行，不创建或调用 .cmd 文件：

```cmd
cd /d C:\Simulation_Study
set "HYC_PY=C:\Simulation_Study\.venv\Scripts\python.exe"
"%HYC_PY%" -B -m HYC.test_scenarios --list-cases

"%HYC_PY%" -B -m HYC.test_scenarios --case sample --mode python --headless
"%HYC_PY%" -B -m HYC.test_scenarios --case external-scene --mode python --headless
"%HYC_PY%" -B -m HYC.test_scenarios --case external-motion --mode python --headless
"%HYC_PY%" -B -m HYC.test_scenarios --case smoke --mode python --headless
"%HYC_PY%" -B -m HYC.test_scenarios --case rotation --mode python --headless
"%HYC_PY%" -B -m HYC.test_scenarios --case grasped-rotation --mode python --headless
"%HYC_PY%" -B -m HYC.test_scenarios --case grasped-rotation-large --mode python --headless
"%HYC_PY%" -B -m HYC.test_scenarios --case kidney-twist --mode python --headless
```

Python 模式验证指令、运动学和统一输入调用，不创建组织或显示窗口。省略 --dt 时自动使用 JSON 的原始步长。
`python -m HYC.test_scenarios` 不带参数时列出场景；`python -m HYC.HYC_External_Driver --case ...` 使用同一个 CLI 实现。

## 实际 CUDA / 组织短链路

如果希望命令行测试明确、直接调用接口函数并默认弹出演示窗口，使用专用入口：

```cmd
"%HYC_PY%" -B -m HYC.test_scenarios.interface_demo --case external-motion --scene wall-traction
"%HYC_PY%" -B -m HYC.test_scenarios.interface_demo --case smoke --scene wall
```

实现见 [interface_demo.py](/C:/Simulation_Study/HYC/test_scenarios/interface_demo.py)：每个阶段直接 input_motion(driver, stage["input"])，每帧直接 driver.step()，不借用 replay/submit 包装。
该入口默认 mode=coupled、显示窗口，并从第 0 帧暂停启动。点击画面并切换到英文输入后，N 单步，空格播放/暂停，Esc 关闭；--autoplay 自动开始，--headless 禁用窗口。终端打印 API 提交阶段和完成帧数。
命令中直接写出 input_motion 和 driver.step 的 PowerShell/CMD 版本、实际角度与画面检查见 [运动播放检查记录](/C:/Simulation_Study/HYC/docs/motion_playback_check.md)。
60 Hz 的 sample/external-scene 请明确 --mode python；这两种纯运动测试不创建组织演示窗口。
接口入口验证：9 项接口/场景回归通过，另实际执行了 --headless 的 3 帧 CUDA smoke，终端确认 input_motion 提交一次、driver.step 完成 3 帧。
2026-12-03 播放修正后，17 项播放/接口/CLI/场景/真实 CUDA 检查全部通过；实际窗口也确认第 0 帧暂停、单步姿态变化及第 60 帧结束状态。

```cmd
"%HYC_PY%" -B -m HYC.test_scenarios --case smoke --mode coupled --scene wall --headless
"%HYC_PY%" -B -m HYC.test_scenarios --case external-motion --mode coupled --scene wall-traction --headless
```

去掉 --headless 可显示实际组织/器械窗口，回放结束后用 Esc 关闭。
--steps 3 可截取前三个用户帧；--output 指定 JSONL 反馈文件。输入文件和配置禁止作为输出目标。
sample 与 external-scene 是 60 Hz 纯运动场景，不能直接送入当前 30 Hz 组织会话；程序会拒绝步长不匹配，不隐式重采样。

## 已夹持组织的专用场景

grasped_rotation 和 twist JSON 只包含转动阶段。普通 --case 回放不会自动执行夹持准备。
如果要测试真实夹持后的转动，应使用原场景的准备流程；这些流程的输入仍经过统一 input_motion。

```cmd
"%HYC_PY%" -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first --phase rotation --rotation-input C:\Simulation_Study\HYC\test_scenarios\grasped_rotation.json --headless
"%HYC_PY%" -B -m HYC.HYC_Genesis_TEST.rotate_then_cut --grasp-first --phase rotation --rotation-input C:\Simulation_Study\HYC\test_scenarios\grasped_rotation_large.json --headless
"%HYC_PY%" -B -m HYC.HYC_Kidney_TEST --phase rotation --rotation-input C:\Simulation_Study\HYC\test_scenarios\twist.json --headless
```

这些专用入口会保存原有日志/数值结果；--headless 表示无窗口，部分阶段仍执行渲染检查，不保存截图。
需要完整夹持后剪切时，Genesis 专用入口使用 --phase both，Kidney 入口使用 --phase full。

## 自定义文件与回归

```cmd
"%HYC_PY%" -B -m HYC.test_scenarios --input C:\Simulation_Study\HYC\test_scenarios\rotation.json --mode python --headless
"%HYC_PY%" -B -m unittest HYC.HYC_External_Driver.test_scenarios HYC.HYC_External_Driver.test_cli HYC.HYC_External_Driver.test_driver HYC.senario_control.HYC_TEST.test_external_io HYC.tests.test_layout -q
```

--case、--input、--stdin 相互排斥。列出场景不创建驱动或原生会话。
本目录只收集现用的输入场景；历史输出、资产元数据和归档记录保留在原有位置。

验证记录：26 项场景/CLI/驱动/I/O/兼容回归通过，覆盖全部 8 份 JSON 的完整 Python 回放。另实际运行了新模块入口的 coupled smoke：3 用户帧，原生子步计数 6/9/12（含初始化的 3 子步）。未将普通 JSON 回放报告为完整夹持/剪切验收。
