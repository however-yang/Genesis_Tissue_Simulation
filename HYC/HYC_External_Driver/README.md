# HYC 外部运动输入驱动

本目录提供可直接调用的 Python 驱动，不使用 `.cmd`、`subprocess` 或 shell 驱动运动。
复用现有 `external_io` 校验、`MotionBridge` 运动计算和 `HYCtissue.CoupledSession` 实际组织耦合。
没有复制参数文件或关节/组织求解代码，也不会自动执行老师的动作序列。

默认不保存任何文件或截图；只有显式传入 `--output` 才保存 JSONL 反馈。

原有 JSON 场景已集中到 [test_scenarios](/C:/Simulation_Study/HYC/test_scenarios/README.md)。使用 `python -m HYC.test_scenarios --list-cases` 列表，`--case` 选择后由回放器调用统一 input_motion；本页旧 --input 路径仍兼容。

## 统一输入与外部函数直连

```python
from HYC.HYC_External_Driver import ExternalMotionDriver, input_motion

def controller(frame):
    return {"grasper": {"pitch_deg": 10.0}, "is_cutting": False}

with ExternalMotionDriver(mode="coupled", scene="wall-traction") as driver:
    receipt = input_motion(driver, controller(driver.frame))
    frame = driver.step(include_surface=False)
```

输入函数只暂存，不改变实际角/位姿或原生子步。字典走内存路径，JSON 文本使用严格解析；两者共享范围、互斥与原子提交规则。
`submit(payload)` 和 `step(payload)` 保持兼容。外层驱动、CoupledSession 与 MotionBridge 共享同一个 InputContext。
关闭/重置后旧上下文失效；物理开始后的故障停止会话，防止把已执行的子步重复播放。
自动回调注册和跨线程队列属于可选后续功能；当前使用显式调用方循环。

## 在 VS Code 中直接启动

打开项目 `C:\Simulation_Study`，选择解释器 `C:\Simulation_Study\.venv\Scripts\python.exe`，
打开本目录的 `run.py`，点击 **Run Python File**。默认打开实际 HYC/组织窗口，初始暂停，等待键盘输入。

若希望用 F5 选择预设，在 VS Code 中将 `C:\Simulation_Study\HYC\HYC_External_Driver` 单独作为文件夹打开。
本目录 `.vscode/launch.json` 提供三个预设：

- `HYC: external keyboard control`：实际 HYC/组织窗口，等待键盘控制。
- `HYC: coupled JSON replay`：实际 HYC/组织窗口，回放 `example_motion.json`。
- `HYC: Python motion only`：只运行 Python 运动回放，不创建组织/GPU 会话。

窗口操作：`1/2` 选择器械，空格运行/暂停，`N` 单步，`R` 重置，`Esc` 退出。
`W/A/S/D` 平移底座，`[/]` 调整 Z，`J/L` 调整 Roll，`I/K` 调整 Pitch，`U/O` 调整 Yaw，
`Z/X` 开合，`C` 切割许可。JSON 回放从第 0 帧暂停，支持 N 单步、空格播放/暂停、Esc 退出，回放完成后保留最后画面；--autoplay 自动开始。点击画面并切换到英文输入后再使用 N。
直接函数调用命令与第 60 帧问题的检查结果见 [运动播放检查记录](/C:/Simulation_Study/HYC/docs/motion_playback_check.md)。
拍摄相机使用场景中老师的默认设置。

## 在自己的 Python 程序中调用

从项目根目录运行自己的 Python 程序，或确保项目根目录位于 Python 导入路径中。

```python
from HYC.HYC_External_Driver import ExternalMotionDriver

with ExternalMotionDriver(mode="python", dt_s=1 / 30) as driver:
    driver.submit({
        "grasper": {"roll_deg": 15, "pitch_deg": 10},
        "is_cutting": False,
    })
    # submit only stages input. Each step advances one fixed timestep.
    for _ in range(30):
        frame = driver.step()
    print(frame.step, frame.time_s)
    print(frame.motion["grasper"]["joints"])
```

实际 HYC/CUDA 与组织耦合：

```python
from HYC.HYC_External_Driver import ExternalMotionDriver

with ExternalMotionDriver(mode="coupled", scene="wall-traction") as driver:
    frame = driver.step({"grasper": {"pitch_deg": 10}, "is_cutting": False})
    print(frame.controls[0].angles_deg)
    print(frame.controls[0].actual)
    print(frame.observation.grip_points)
```

`mode="python"` 返回 `PythonMotionFrame`，包含 `step`、`time_s`、`stage` 和 `motion`。
`mode="coupled"` 返回原有 `CoupledFrame`，保留实际部件变换、夹口间隙、组织接触和载荷反馈。
核心 API 不创建显示窗口；需要窗口时使用 `run.py`。退出 `with` 后驱动关闭，耦合模式释放原生会话。

JSON 回放：

```python
from HYC.HYC_External_Driver import ExternalMotionDriver

with ExternalMotionDriver(mode="python", dt_s=1 / 30) as driver:
    for frame in driver.replay("HYC/HYC_External_Driver/example_motion.json"):
        print(frame.step, frame.stage)
```

`replay()` 会在第一帧之前校验整份 JSON，包括后续阶段的关节范围。
文件中的 `dt_s` 必须匹配驱动的固定步长；不进行隐式重采样。
纯 Python API 未提供 `dt_s` 时使用统一配置中的 `external_scene.dt_s`；耦合模式使用组织配置的固定步长。

## 不使用 CMD 文件的终端启动方式

以下命令在项目根目录执行，直接调用 Python：

```cmd
rem 实际 HYC/组织窗口，键盘控制
.venv\Scripts\python.exe -B HYC\HYC_External_Driver\run.py

rem JSON 回放与实际组织耦合
.venv\Scripts\python.exe -B -m HYC.HYC_External_Driver --input HYC\HYC_External_Driver\example_motion.json

rem 只运行 Python 运动，自动使用输入 JSON 的 dt_s
.venv\Scripts\python.exe -B -m HYC.HYC_External_Driver --mode python --input HYC\HYC_External_Driver\example_motion.json

rem 无窗口的实际耦合回放，只运行前三帧
.venv\Scripts\python.exe -B -m HYC.HYC_External_Driver --headless --input HYC\HYC_External_Driver\example_motion.json --steps 3

rem 可选：保存 JSONL 反馈，不保存图片
.venv\Scripts\python.exe -B -m HYC.HYC_External_Driver --mode python --input HYC\HYC_External_Driver\example_motion.json --output HYC\HYC_External_Driver\outputs\feedback.jsonl
```

实时逐帧文本输入也可使用 `--stdin --headless`，每行一个 JSON 指令，读到一行推进一帧。
空行忽略，输入结束后退出；`--steps` 可限制总帧数。每帧反馈输出到标准输出，结束信息写入标准错误。

```cmd
.venv\Scripts\python.exe -B -m HYC.HYC_External_Driver --mode python --dt 0.03333333333333333 --stdin --headless
```

启动后输入，例如：

```json
{"grasper": {"pitch_deg": 10}, "is_cutting": false}
{}
```

第一行设置目标并推进一帧，第二行继续推进一帧。Windows 终端输入 Ctrl+Z 后回车结束输入。
这提供 Python/JSON/标准输入接口，未新增串口或网络服务；外部设备程序可将收到的指令交给 `driver.step(payload)`。

## 输入约定与检查

位置和间隙用 cm，角度用度，速度用 cm/s 或度/s，步长用秒，四元数顺序为 `(x,y,z,w)`。
字段、有限数、关节范围、绝对位姿与速度互斥规则继续由现有 `external_io` 和 `MotionBridge` 校验。
速度指令持续作用直到替换或设为零；绝对位置/朝向会取消对应速度。
耦合模式由 CUDA 子步推进关节，Python 不重复推进。具体输入字段见项目的 `external_io/README.md`。

```cmd
rem 驱动调度、输入校验与生命周期
.venv\Scripts\python.exe -B -m unittest HYC.HYC_External_Driver.test_driver -v

rem 标准输入逐帧控制、JSON 回放与可选输出
.venv\Scripts\python.exe -B -m unittest HYC.HYC_External_Driver.test_cli -v

rem 实际 GPU 子步、反馈和内存渲染，无截图
.venv\Scripts\python.exe -B -m unittest HYC.HYC_External_Driver.test_coupled_driver -v
```
