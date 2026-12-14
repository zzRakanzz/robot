# GluePlan SDK 0.1.13.dev14

[安装包](glueplan_sdk-0.1.13.dev14-py3-none-any.whl) · [源码、训练与示例](glueplan_sdk-0.1.13.dev14-source.zip) · [校验值](SHA256SUMS-0.1.13.dev14.txt) · [工程师交接](ENGINEER_HANDOFF.md)

面向已登记 ABB 工站的研究版。下载同版源码 ZIP 和 wheel，解压源码后将 wheel 放到源码根目录。以下命令在该目录运行。[主分支](https://github.com/zzRakanzz/robot/tree/main)保留工程师联调基线。[上一版](https://github.com/zzRakanzz/robot/tree/650146ee32f3210fa463dd5c5cee89c41c9af919)可用于接续原有计算，旧检查点请保留原安装环境。

独立安装通过 1015 项测试。从空目录启动同版安装包，三条指定胶路中，初始连通 1 条，联合复核通过 3 条，实际加工机械臂 2 台，仿真周期 50.934 秒。该结果只覆盖三条指定胶路，整车冷启动另计。实机试验待补充。

[安装核对](PACKAGE_VALIDATION.json) · [三条胶路联合复核](REAL_STATION_VALIDATION.json) · [早期覆盖对照](CURRENT_BENCHMARK.json) · [更新记录](CHANGELOG.md)

## 0.1.13.dev14 · 从待机位恢复未贯通路线

使用 Python 3.11 及以上版本。下载同版安装包和源码，进入解压后的源码根目录，将安装包放在该目录后运行以下命令。工站需先按[输入说明](input_output.md)登记。不要在旧版结果目录中启动新版求解。

```powershell
python -m pip install "./glueplan_sdk-0.1.13.dev14-py3-none-any.whl[geometry,solver,export]"
python -c "import glueplan; print(glueplan.__version__, glueplan.__file__)"
python examples/solve_station.py station.zip results/single --extract-to inputs/single --fleet --calls 6 --plane-y 0 --tasks G_R22_019 --export exports/single
```

单条示例使用已登记的 Hercules 工站，不载入早期路线。其他车型请替换胶路编号和车身中面参数。指定 `--tasks` 时，`complete` 仅指所选集合，`scope=selected`，`all_active_complete=false`。整批验收使用不带 `--tasks` 的命令并检查 `all_active_complete`。恢复时保持原任务列表、顺序及工站输入不变。

### 三条困难胶路复测

在另一个空目录测试换喷口、关胶接入和任务穿插。使用相同工站时可以复用已解压的原始输入。结果目录必须独立。

```powershell
python examples/solve_station.py inputs/single results/trio --fleet --calls 24 --plane-y 0 --tasks G_R12_007 G_R12_008 G_R22_019 --export exports/trio
```

进程输出逐行 JSON。用 `fleet_coverage` 查看初始规划进度，用 `fleet_recovered` 查看补路后当前时间表的覆盖量。最终 `fleet_result.connected` 仅统计初始贯通数，`verified` 包含补路后的核验结果。若仍有缺口，查看 `pending_task_ids`。该字段为 null 时表示尚无逐条结论。只有整批复核通过后才导出指定范围的数据。见[交接指南](ENGINEER_HANDOFF.md)。

### 工程软件调用四机规划

工程端可在后台启动 Python 子进程。将以下命令中的路径换成实际路径。示例车身中面 Y 坐标为 0 m，首次使用空结果目录，运动模板关闭。

```powershell
python examples/solve_station.py "station.zip" "results/run01" --extract-to "inputs/car01" --fleet --calls 550 --plane-y 0 --export "exports/run01"
```

原进程已退出且结果目录有完整检查点时，可用同一工站目录继续。

```powershell
python examples/solve_station.py "inputs/car01" "results/run01" --fleet --resume --calls 550 --plane-y 0 --export "exports/run01"
```

从标准输出逐行读取 JSON，标准错误单独保存。普通消息给出当前阶段及局部进度，最终消息的 stage 为 fleet_result。requested 是活动胶路总数，connected 是联合修复前已连通数量，verified 是联合复核通过数量。进程返回 0 仅表明调用正常结束。只有最终消息 complete 为 true 时，程序才会按 --export 指定的路径导出全批次结果。等待阶段请保留子进程，避免重复启动。

工站总进度条读取 stage 为 fleet_coverage 的消息。call 为累计调用次数，completed 为当前完整连通的胶路数，total 为请求数量。这类消息在保存检查点后发出。其它阶段的 completed 和 total 可能只对应一次局部搜索。no_connected_chain 表示当前预算内尚未形成完整路线，可增大累计调用上限后续算。

### 本地研究版的续算与进度

宿主程序可在 `fleet_coverage` 事件中读取 `task_id`、`layer`、`status` 和 `stalled_calls`。其中 `along` 表示沿胶搜索，`entry_exit` 表示连接进退场。分配初期部分字段可为空。停滞次数只统计当前连续停滞的搜索轮次。

当 `fleet_result.refinement_trigger` 为 `coverage_plateau` 且整批未通过时，同一累计预算下的 `--resume` 将恢复联合复核。要继续搜索未贯通胶路，请将 `--calls` 提高到上轮 `planning_limit` 以上，例如从 550 提至 650。程序保留已找到的路线和累计调用次数，重新统计两层搜索的停滞情况。若再次停滞，仍可提前进入联合修复。请勿用本地研究版覆盖正在运行的旧版检查点。


完整 API、训练数据准备与核验说明见同版源码包中的 README.md 和 docs 目录。
