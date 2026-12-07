# HYC 当前验证入口

老版本源码快照、2026-11-27 的验证记录和构建缓存已统一移入 [archive](../archive/README.md)。

- [2026-11-27 验证摘要](../archive/verification-20261127/summary.json)
- [旧验证完整说明](../archive/verification-20261127/README.md)
- [2026-12-02 归档核查](archive-20261202/summary.json)
- [逐文件归档清单](../archive/archival_manifest-20261202.csv)

compile_standalone.cmd 保留为当前独立 CUDA 构建验证入口，重新执行时生成新的 standalone-build/，不复用归档缓存。当前源码和运行 DLL 保持在原运行目录。
