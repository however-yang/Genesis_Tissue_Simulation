# 运动接口与第 60 帧显示问题检查

检查日期：2026-12-03。场景为 `wall-traction`，输入为夹钳 Roll 15°、Pitch 10°、切割关闭。

## 结论

`input_motion()` 正常暂存输入，`driver.step()` 正常逐帧推进 CUDA 关节，实际器械矩阵与画面都会改变。本次没有发现 Python 和 CUDA 重复推进关节。

原命令 `all(view.show(driver.step()) for _ in range(60))` 会依次推进并显示第 1～60 帧，然后 `hold()` 保留第 60 帧。它没有先显示第 0 帧，也没有等待用户开始播放。`all()` 使用生成器，并不是提前求出 60 帧；问题是自动开始、动作很短，以及最终停留画面容易被当作初始画面。

该输入只设置一次固定目标，并不表示“连续旋转 60 步”。配置的 Roll 上限为 90°/s、Pitch 上限为 60°/s，用户步长为 1/30 s，因此分别每帧增加 3°、2°，到第 5 帧就到位。后面的 55 帧保持目标姿态。

## 实际 CUDA 数值检查

调用统一入口后，用户帧仍为 0，原生子步数仍为 3；输入本身没有推进时间。随后显式调用 `driver.step()` 得到：

| 用户帧 | 模拟时间 / s | 原生子步 | Roll / deg | Pitch / deg |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.000000 | 3 | 0 | 0 |
| 1 | 0.033333 | 6 | 3 | 2 |
| 2 | 0.066667 | 9 | 6 | 4 |
| 5 | 0.166667 | 18 | 15 | 10 |
| 60 | 2.000000 | 183 | 15 | 10 |

测试将 Python `ArticulatedInstrument.advance()` 替换为报错函数；整个 coupled 流程仍通过，说明这一分支没有再次调用 Python 推进关节。子步数包含初始化的 3 子步，每个用户帧只新增配置要求的 3 子步。

渲染检查固定第 0 帧的组织表面、观测和相机，只更新器械实际矩阵，不叠加时间或帧数文字。相对初始图像，第 1 帧有 16,441 个像素、第 5 帧有 26,264 个像素的最大通道差值超过 5，确认画面中的器械发生变化。图像仅在内存中比较，不保存截图。

这验证的是器械的运动与显示，不是组织已被夹持后的受力扭转；当前三轴腕部仍采用指定运动学。真实夹持后转动应使用带夹持准备的专用场景。

## 播放修正

`MotionViewer.play(frames, autoplay=False)` 先显示当前帧，默认暂停，再按用户操作消费生成器：

- 初始显示 `step 0 / PAUSED`，暂停期间不调用 `next(frames)` 或 `driver.step()`。
- 空格切换连续播放与暂停。
- N 单步推进一帧，并保持暂停；运行中按 N 也会转入暂停。
- Esc 或关闭窗口停止消费后续帧。
- 回放完成后显示 `FINISHED`；调用 `hold(playback_state="FINISHED")` 保留末帧。

传入生成器 `(driver.step() for _ in range(60))`。如果先用 `list(...)` 求出全部帧，物理仍会在播放前执行完，无法用窗口暂停控制求解。

`HYC.test_scenarios.interface_demo` 和 `HYC.HYC_External_Driver` 的窗口序列回放均已接入此方法，默认初始暂停；`--autoplay` 可恢复自动开始。无窗口的运行继续自动执行。原有 `show(frame)` 保留为显示已经生成的一帧的接口。

实际窗口已观察到第 0 帧暂停、单步后姿态变化、连续播放中的 `PLAYING` 和第 60 帧的 `FINISHED`，并正常通过 Esc 关闭。

本机中文输入法曾拦截 N，显示拼音候选而未将快捷键交给窗口。使用前点击演示画面并切换到英文输入；不要在中文拼音组合状态下测试 N 单步。

## 直接调用函数的命令

在 PowerShell 中执行以下整段。输入字典通过内存传递；没有 JSON 文件或模块回放包装：

```powershell
Set-Location C:\Simulation_Study
& 'C:\Simulation_Study\.venv\Scripts\python.exe' -B -c @'
from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion
from HYC.HYC_External_Driver.viewer import MotionViewer

with ExternalMotionDriver(mode="coupled", scene="wall-traction") as driver:
    view = MotionViewer(driver)
    try:
        input_motion(driver, {"grasper": {"roll_deg": 15, "pitch_deg": 10}, "is_cutting": False})
        finished = view.play((driver.step() for _ in range(60)))
        if finished:
            view.hold(playback_state="FINISHED")
    finally:
        view.close()
'@
```

`input_motion(driver, {...})` 是输入函数的实际调用位置；`driver.step()` 在生成器中，只有开始播放或单步时才执行。`range(60)` 只限定总帧数，不是初始帧数。建议先逐次按 N 观察前 5 帧，再按空格播放余下帧。

CMD 的等价单行版本，已用实际窗口检查：

```cmd
cd /d C:\Simulation_Study
"C:\Simulation_Study\.venv\Scripts\python.exe" -B -c "from HYC.HYC_External_Driver import ExternalMotionDriver,input_motion; from HYC.HYC_External_Driver.viewer import MotionViewer; driver=ExternalMotionDriver(mode='coupled',scene='wall-traction'); view=MotionViewer(driver); input_motion(driver,{'grasper':{'roll_deg':15,'pitch_deg':10},'is_cutting':False}); finished=view.play((driver.step() for _ in range(60))); view.hold(playback_state='FINISHED') if finished else None; view.close(); driver.close()"
```

回放 JSON 场景并从第 0 帧暂停：

```powershell
& 'C:\Simulation_Study\.venv\Scripts\python.exe' -B -m HYC.test_scenarios.interface_demo --case external-motion --scene wall-traction
```

## 回归检查

```powershell
Set-Location C:\Simulation_Study
& 'C:\Simulation_Study\.venv\Scripts\python.exe' -B -m unittest HYC.HYC_External_Driver.test_viewer HYC.HYC_External_Driver.test_interface_demo HYC.HYC_External_Driver.test_cli HYC.HYC_External_Driver.test_scenarios HYC.HYC_External_Driver.test_coupled_driver -v
```

覆盖初始暂停、N 单步、空格切换、Esc 不推进、生成器结束、默认窗口入口、反馈不提前输出、JSON 场景、真实 CUDA 60 帧和器械渲染变化。

最终执行结果：17 项测试全部通过，用时 9.738 s；真实 CUDA 角度、子步计数和器械像素变化与上表一致。
