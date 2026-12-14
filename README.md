# GluePlan SDK 0.1.13.dev16

[安装包](glueplan_sdk-0.1.13.dev16-py3-none-any.whl) · [源码、训练与示例](glueplan_sdk-0.1.13.dev16-source.zip) · [校验值](SHA256SUMS-0.1.13.dev16.txt) · [工程师交接](ENGINEER_HANDOFF.md)

面向已登记 ABB 工站的研究版。下载同版源码 ZIP 和 wheel，解压源码后将 wheel 放到源码根目录。以下命令在该目录运行。[主分支](https://github.com/zzRakanzz/robot/tree/main)保留工程师联调基线。[上一版](https://github.com/zzRakanzz/robot/tree/a6a3a0d320f4035202092a71eb1e939e970f2ef1)可用于接续原有计算，旧检查点请保留原安装环境。

独立安装通过 1059 项测试。从空目录启动同版安装包，三条指定胶路中，初始连通 1 条，联合复核通过 3 条，实际加工机械臂 1 台，仿真周期 27.756 秒。该结果只覆盖三条指定胶路，整车冷启动另计。在同一输入和 24 次规划调用下，dev14 的对应仿真周期为 50.934 秒，使用两台机械臂。两次独立运行的任务归属不同。实机试验待补充。

[安装核对](PACKAGE_VALIDATION.json) · [三条胶路联合复核](REAL_STATION_VALIDATION.json) · [早期覆盖对照](CURRENT_BENCHMARK.json) · [更新记录](CHANGELOG.md)

## 0.1.13.dev16 · 多阶段续算与四机时间表优化（研究分支）

使用 Python 3.11 及以上版本。下载同版安装包和源码，进入解压后的源码根目录，将安装包放在该目录后运行以下命令。工站需先按[输入说明](input_output.md)登记。不要在旧版结果目录中启动新版求解。

```powershell
python -m pip install "./glueplan_sdk-0.1.13.dev16-py3-none-any.whl[geometry,solver,export]"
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

在第一次成功插入胶路之前，程序会将本轮每条胶路的沿胶搜索结果写入 `trace_history.json`。同一批次恢复时，`fleet_trace_restored.completed` 统计恢复的搜索记录，包括本轮尝试后仍无解的记录。一条胶路可参加多轮搜索，这个数字不能当作通过条数。正在计算的那一条从头尝试。重启后只有同一工站、同一分配、同一起始时间表及相同搜索参数下的记录可用。

示例程序输出的 `fleet_recovery` 消息带有 `trace_wave` 时，`task_id` 和 `robot_id` 表示正在尝试的胶路和执行臂。`candidate_number` 从 1 开始计数，`candidate_count` 为该胶路本轮待尝试的候选数。找到沿胶轨迹后还需核验接入、退出及其他机械臂的时序。

整批结果中的 `local_window_count` 仅表示通过共同开胶区间检查的组合数。程序还会核对这些组合前后的运动，并在末机完工时间不增加且共同开胶时间延长时替换原时间表。可在 `window_candidates.json` 的 `schedule_trials` 查看耗时下界、受阻的机械臂对或联合核验结果。最终并行时长应从导出的各臂开关胶时刻计算。

转场检查按段和段内采样分别上报。宿主程序可用以下两种消息分别更新总进度和局部进度。

| stage | completed / total | 其他字段 |
|---|---|---|
| `fleet_connections` | 已检查段数 / 转场总段数 | 读取 `static_pass` 判断该段是否通过。失败详情见 `failure`，实际采样数见 `samples` |
| `fleet_connection_samples` | 当前转场已检查采样点数 / 当前转场计划采样点数 | `robot_id`、`source_task_id`、`target_task_id` 表示执行臂及起止任务。仅超过 128 个采样点时上报，包含开始、每 128 点及正常结束 |

每段首尾和相邻指令的共享端点均计入采样数，已缓存的姿态仍计数。中途发现干涉时提前结束该段，以 `fleet_connections` 的结果为准。段内进度只用于显示。续算时以完整保存的转场为单位。

每次成功插入胶路时，SDK 同时保存各机械臂的剩余入口搜索预算、已经尝试的入口和待处理姿态。恢复时，如沿胶候选与上次相同，`fleet_restored.entry_budget_remaining` 按机械臂编号列出剩余查询次数。候选改变时该值为空，入口搜索会重新开始。上次成功插入之后、下次保存之前尚未完成的计算可能重复。

时序网络的可选训练与消融试验见[净距历史与相邻时差探查](gap_history.md)。默认整批规划不依赖这组实验权重。

收到 `fleet_recovered` 表示有胶路已插入当前时间表。中断后，以同一工站、同一结果目录、同一版本及同一配置恢复。若任务归属和起始时间表一致，求解器重新检查恢复后各机械臂之间的净距，通过后发出 `fleet_restored`。此时 `completed` 包含已经恢复的任务，`pending_task_ids` 列出仍需搜索的胶路。请以最终 `fleet_result` 判断整批完成情况。更改分配或起始时间表后，求解器重新计算对应的修复路线。保留整个结果目录，单独复制 checkpoint.json 不能续算。

需要一次启动并在剩余预算内继续搜索时，传入 `--fleet --continue-on-plateau --calls 550`，或在 Python 的 `solve_fleet` 中设置 `continue_on_plateau=True`。550 表示分配和补路的累计调用上限，联合复核另计。初次停滞时先尝试联合修复。若结果仍为部分通过或尚无完整路线，SDK 保存当前进度并发送 `fleet_continue`，在同一批次中继续求解。该事件的 `completed` 表示独立连通数，`verified` 表示本轮联合复核通过数，`pending_task_ids` 列出剩余任务。

覆盖数没有提高时，SDK 跳过中间重复的联合修复，在预算用尽时再次复核。整批提前通过后立即结束。中断后使用原目录、原参数和 `--resume`。若仍有未检查的转场或待解的时序冲突，程序会返回对应阶段，避免重复消耗沿胶搜索预算。未开启自动续算时采用下述手动方式。

宿主程序可在 `fleet_coverage` 事件中读取 `task_id`、`layer`、`status` 和 `stalled_calls`。其中 `along` 表示沿胶搜索，`entry_exit` 表示连接进退场。分配初期部分字段可为空。停滞次数只统计当前连续停滞的搜索轮次。

当 `fleet_result.refinement_trigger` 为 `coverage_plateau` 且整批未通过时，同一累计预算下的 `--resume` 将恢复联合复核。要继续搜索未贯通胶路，请将 `--calls` 提高到上轮 `planning_limit` 以上，例如从 550 提至 650。程序保留已找到的路线和累计调用次数，重新统计两层搜索的停滞情况。若再次停滞，仍可提前进入联合修复。请勿用本地研究版覆盖正在运行的旧版检查点。


完整 API、训练数据准备与核验说明见同版源码包中的 README.md 和 docs 目录。
