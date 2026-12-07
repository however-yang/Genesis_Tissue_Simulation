# HYC 统一历史归档

- native-build-before-move/：HYCtissue 迁移前的原生构建缓存。
- standalone-build-before-move/：独立 CUDA 运动测试迁移前的构建缓存。
- documentation/：迁移前的 HYCtissue 说明。
- migration-tools/：本次一次性整理脚本的文本记录，不是运行入口。
- verification-history/：原 verification/history 中的旧源码快照、参数验证和 CUDA 验证记录。
- verification-20261127/：2026-11-27 的迁移验证结果、Genesis 短链路记录及独立 CUDA 构建产物。
- test-results/：HYCtissue、HYC_Genesis_TEST、HYC_Kidney_TEST 和 HYC_TEST 的旧报告、轨迹、截图。
- flowcharts-20261124/：2026-11-24 的历史架构图、Draw.io 源文件和预览。

本目录统一保存老版本资料；当前源码、唯一参数文件、运行 DLL 与老师依赖仍在各自运行目录。两条现用 CUDA 链路不是废弃版本。

2026-12-02 新集中归档 323 个文件，原始内容全部保留，迁移前后 SHA256 一致。清单见 [archival_manifest-20261202.csv](archival_manifest-20261202.csv)，本次核查见 [归档验证](../verification/archive-20261202/summary.json)。此前已有的历史缓存与说明继续留在本目录。

缓存和旧日志包含历史绝对路径，不作为当前运行入口。新构建与新结果继续写入运行目录；外部输入加载器兼容旧历史文件路径，并优先读取运行目录中新生成的文件。

历史记录原文未改写。原迁移清单仍在 [migration_manifest.csv](../migration_manifest.csv) 和 [history_migration_manifest.csv](../history_migration_manifest.csv)；其中已归档文件的位置可通过本次归档清单查找。
