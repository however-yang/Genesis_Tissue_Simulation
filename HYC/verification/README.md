# 2026-11-27 HYC 目录集中验证

结果见 [summary.json](summary.json)。本次将 HYC 输入到输出的实现迁入同一目录，并复制老师运行依赖。

- 66 项 Python 回归测试通过：场景接口、运动驱动、输入输出、统一参数、CUDA 适配和外部 CLI。
- 5 项目录检查通过：独立导入、老师副本哈希、CUDA include 完整性、原配置/输入路径兼容及原导入类型一致。
- 4 项真实 GPU 耦合接口与外部驱动测试通过。
- 独立 CUDA 程序在新目录重新编译，29,768 项断言通过。记录位于 standalone-build/Testing/Temporary/LastTest.log。
- [Genesis 短全链路](genesis-smoke/report.json) 通过：2 用户帧联合求解、实际器械与组织反馈、内存渲染和结果检查。
- [迁移前后对比](relocation_baseline.json)：180 帧运动输出及 948 字节 CUDA 参数包完全一致。
- 新模块、旧模块及直接运行文件的入口均通过，新旧 CLI 输出相同。
- 40 份老师依赖副本与原文件哈希一致；集成 DLL 二进制内容保持一致。
- 71 个历史 HYC 验证文件移入 history/ 或 archive/，迁移后哈希一致。

只生成日志与数据记录，没有打开交互窗口。旧缓存与历史结果不作为当前源码或参数来源。

来源清单为 [migration_manifest.csv](../migration_manifest.csv)，历史文件清单为 [history_migration_manifest.csv](../history_migration_manifest.csv)。前者同时记录迁移前哈希、初次整理后哈希及最终文件哈希。
