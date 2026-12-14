# GluePlan SDK 0.1.13.dev16

[安装包](glueplan_sdk-0.1.13.dev16-py3-none-any.whl) · [源码、训练与示例](glueplan_sdk-0.1.13.dev16-source.zip) · [校验值](SHA256SUMS-0.1.13.dev16.txt) · [工程师交接](ENGINEER_HANDOFF.md)

面向已登记 ABB 工站的研究版。下载同版源码 ZIP 和 wheel，解压源码后将 wheel 放到源码根目录。以下命令在该目录运行。[主分支](https://github.com/zzRakanzz/robot/tree/main)保留工程师联调基线。[上一版](https://github.com/zzRakanzz/robot/tree/a6a3a0d320f4035202092a71eb1e939e970f2ef1)可用于接续原有计算，旧检查点请保留原安装环境。

独立安装通过 1059 项测试。从空目录启动同版安装包，三条指定胶路中，初始连通 1 条，联合复核通过 3 条，实际加工机械臂 1 台，仿真周期 27.756 秒。该结果只覆盖三条指定胶路，整车冷启动另计。在同一输入和 24 次规划调用下，dev14 的对应仿真周期为 50.934 秒，使用两台机械臂。两次独立运行的任务归属不同。实机试验待补充。

[安装核对](PACKAGE_VALIDATION.json) · [三条胶路联合复核](REAL_STATION_VALIDATION.json) · [早期覆盖对照](CURRENT_BENCHMARK.json) · [更新记录](CHANGELOG.md)
