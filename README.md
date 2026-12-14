# GluePlan SDK 0.1.13.dev13

[安装包](glueplan_sdk-0.1.13.dev13-py3-none-any.whl) · [源码、训练与示例](glueplan_sdk-0.1.13.dev13-source.zip) · [校验值](SHA256SUMS-0.1.13.dev13.txt) · [工程师交接](ENGINEER_HANDOFF.md)

面向已登记 ABB 工站的研究版。下载同版源码 ZIP 和 wheel，解压源码后将 wheel 放到源码根目录。以下命令在该目录运行。[主分支](https://github.com/zzRakanzz/robot/tree/main)保留工程师联调基线。[上一版](https://github.com/zzRakanzz/robot/tree/59bfb15447feab19c4bc8b1c5aecd013fb0f5489)可用于接续原有计算，旧检查点请保留原安装环境。

独立目录安装测试通过 1007 项。打包前的同算法源码在已登记工站上以 6 轮预算从空目录完成 G_R22_019 的进场、开胶、关胶与回位。单台工作，三台待机，仿真周期为 36.951 秒。整车冷启动仍在计算，未进行实机认证。原始车身和生产程序由工程师在本地提供。

[安装核对](PACKAGE_VALIDATION.json) · [单条仿真](REAL_STATION_VALIDATION.json) · [早期覆盖对照](CURRENT_BENCHMARK.json) · [更新记录](CHANGELOG.md)

## 0.1.13.dev13 · 闭门车身入口恢复

使用 Python 3.11 及以上版本。下载同版安装包和源码，进入解压后的源码根目录，将安装包放在该目录后运行以下命令。工站需先按[输入说明](input_output.md)登记。不要在旧版结果目录中启动新版求解。

```powershell
python -m pip install "./glueplan_sdk-0.1.13.dev13-py3-none-any.whl[geometry,solver,export]"
python -c "import glueplan; print(glueplan.__version__, glueplan.__file__)"
python examples/solve_station.py station.zip results/single --extract-to inputs/single --fleet --calls 6 --plane-y 0 --tasks G_R22_019 --export exports/single
```

单条示例使用已登记的 Hercules 工站，不载入早期路线。其他车型请替换胶路编号和车身中面参数。指定 `--tasks` 时，`complete` 仅指所选集合，`scope=selected`，`all_active_complete=false`。整批验收使用不带 `--tasks` 的命令并检查 `all_active_complete`。恢复时保持原任务列表、顺序及工站输入不变。

独立仿真中，单条示例由 R12 选择 0° 喷口，三台邻机保持待机。单条结果不用于估计整车节拍。本版保留已有网络权重，改变入口初值、连杆间隙反馈和重试顺序。见[交接指南](ENGINEER_HANDOFF.md)。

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
