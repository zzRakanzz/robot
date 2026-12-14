# 多机器人连续涂胶研究版交接指南

## 1　选择程序和工站

| 入口 | 对应验证范围 |
|---|---|
| [工程师主分支](https://github.com/zzRakanzz/robot/tree/main) | 已交接的 0.1.12rc1，保留已有工程师联调基准 |
| [开发分支](https://github.com/zzRakanzz/robot/tree/codex/neural-common-clock) | 0.1.13.dev17。用于新工站独立求解、断点续算和联合核验 |
| [历史整车对照](https://github.com/zzRakanzz/robot/tree/56c090a58188ad3f544066b384331781be08f51e) | dev11 的 394.634 秒来自 164 条已有路线的仿真续算 |

请在测试报告中注明代码版本、工站、胶路范围及是否复用了已有结果。主分支仍为工程师联调基线。开发分支更新不改变已交接的 EXE 或内嵌 Python 环境。请把原始 CAD、位姿、工艺程序与控制器资料留在团队的受控目录。

### 首次求解与恢复

解压同版源码包，在宿主软件实际使用的 Python 环境安装 wheel 和几何、导出、求解依赖。用 `python -c "import glueplan;print(glueplan.__version__,glueplan.__file__)"` 确认使用 0.1.13.dev17。以下命令在源码根目录执行。示例假设车身纵向中面为世界坐标 Y=0 m。

```powershell
python examples/solve_station.py station.zip results/run01 --extract-to inputs/car01 --fleet --continue-on-plateau --entry-budget 12000 --calls 550 --plane-y 0 --export exports/run01
python examples/solve_station.py inputs/car01 results/run01 --fleet --continue-on-plateau --entry-budget 12000 --resume --calls 550 --plane-y 0 --export exports/run01
```

第二行仅在原进程退出并且需要恢复时执行。保留整个结果目录和原始工站目录。550 为累计调用预算，预算耗尽后可增加。每轮成功保存时，宿主软件从标准输出读取 fleet_coverage 消息，使用 completed 和 total 展示连通进度。只有 fleet_result 消息中 all_active_complete 为真才接收全工站导出。指定 --tasks 时，complete 只对应所选范围，恢复时需重复原任务列表。进程退出码 0、目录导入成功或本轮尚无完整连接均不表示全批通过。

每个任务只允许一个进程写入。工站、导轨或胶路变化时使用新的输入目录与空结果目录。若需要验证无历史路线的求解能力，请保留输入包摘要、冷启动日志与所用版本，并关闭运动模板。上面的 --fleet 命令已关闭运动模板。

### 进度、终态与导出

当初始路线为零且已产生沿胶候选时，保留非零的 entry_budget 和 max_trials 才能从待机位置恢复。若直接调用 Python，请显式传入 entry_budget=12000，按工站登记值传入 reflection_plane_y_m，并使用 use_motion_shapes=False 关闭历史模板。该预算用于搜索入口，消耗量受几何难度影响。

| 消息或字段 | 宿主软件应显示的内容 |
|---|---|
| fleet_coverage | 本轮初始候选数 completed / total |
| fleet_recovered | 当前已插入的合计数 completed / total、本次执行臂 robot_id、新增胶路 recovered_task_ids、剩余胶路 pending_task_ids |
| fleet_result | connected 为补路前贯通数，verified 为最后通过核验的数量。pending_task_ids 为 null 时不能推断已全部覆盖 |
| no_connected_chain | 尚无可导出路线。保留检查点，增加累计调用预算后续算 |

按 seam_id 区分胶路。穿插加工时，A 关胶后可能先加工 B，再完成 A 的退出。DISPENSE_OFF 记录关胶，TASK_COMPLETE 记录所属任务最终退出或完成的时刻。NOZZLE_SELECT 均发生在关胶状态。不要按完成顺序还原开胶顺序。

## 2　换车型、机器人或导轨

工站按[工站输入与生命周期](input_output.md)准备。先完成坐标系、单位、关节方向与零点、工具喷口、车身和胶路的登记，再使用 `examples/prepare_station_inputs.py` 封装。桌面入口与 SDK 入口共享同一套工站文件。现场原始 CAD 压缩包需要完成登记后才能参与几何计算。

- 工站输入以实际机器人名册确定数量。逐台登记基座、初始轴位、外轴方向、有效行程、轴限速和工具信息。车身两端的独立轨道各自给出固定端点。不得为单条胶路平移轨道或跨过断口。
- 变更车型时更新车身几何、胶路坐标及方向、开关胶边界、工艺侧别和先后关系。以空间位置判定执行侧，保留原始胶路顺序。不同车型使用独立的解包和结果目录。
- 已有可执行候选的团队可以按[候选输入](candidate_axis_limits.md)提交不同轴数的运动数据与检查依据。更换机械臂类型并从 CAD 直接生成路径还需提供对应的运动学和实体几何计算。真实工站验证范围为一款车型、四台 ABB IRB4400 和各自的 E1。
- 注册与几何求解分开。导入完成后核对名册、胶路数、坐标及导轨范围。仅调用工站信息查询时，结果目录可以为空。

## 3　调用与续算

使用已安装算法依赖的 Python 环境。在当前源码根目录将 `src` 放在 Python 的导入路径首位。保留完整的运行结果目录，单独拷贝导出表只适合分析。

```python
from pathlib import Path
from glueplan import Planner, import_station

base = Path("workcells") / "vehicle_A"
base.mkdir(parents=True, exist_ok=True)
station = import_station("station.zip", extract_to=base / "input")
with Planner(station, results_dir=base / "runs") as planner:
    catalog = planner.catalog()
    job = planner.allocate()
    if not job.get("joint_verified"):
        job = planner.plan(job)
    if job.get("accepted") and job.get("joint_verified"):
        planner.export(job, destination=base / "exports" / job["run_id"])
        improved = planner.optimize(job)
        if (improved.get("joint_verified") and improved.get("accepted")
                and improved["run_id"] != job["run_id"]):
            planner.export(improved, destination=base / "exports" / improved["run_id"])
    else:
        print(job["run_id"], job.get("pending_reasons"))
```

示例展示首次解包与一次续算。再次打开时使用已解包的输入目录。尚未完成时保存本次返回值和运行目录，在同一工站与结果目录中用 `planner.plan(job)` 继续。ABB 模式的 `verify` 也会推进计算。使用新的空目录导出每个批次。

## 4　识别受阻原因

| 观测 | 处理 | 复查重点 |
|---|---|---|
| 沿胶中途受阻 | 用局部接触和人工动作偏好排序其他喷口、腕姿及外轴候选 | 逐点跟踪、关节连续性和整枪净距 |
| 沿胶已通，单端被阻 | 换入口、过渡姿态、执行臂，保留可复用的沿胶段 | 完整进场和退出、返回路径 |
| 单臂通过，联合受阻 | 沿受阻机对的运动进度移动关胶等待，调整进入先后 | 包含停留和回位的共同时间表 |
| 可用候选已穷尽 | 列明失败动作、关节或接触零件及剩余限制，提交人工审查 | 区分限定候选内无解、预算耗尽和物理不可达 |

接触动作与时序模型分别负责候选选择和调整优先级。输出通过资格取决于几何计算。当前转场调速采用[等待与运动余量](shared_gap.md)，没有把网络得分计入机间净距。训练与研究记录见[几何学习](training_geometry_policies.md)和[时序预约](neural_common_clock.md)。

## 5　比较两个结果目录

```text
python examples/compare_schedules.py exports/A exports/B comparison.json
```

该工具只依赖 Python 标准库，从两个 `result.json` 读取通过共同核验的实际开关胶时刻。它比较场景、约束、实体信息、执行名册与胶路集合。使用不同的输出文件名保留原始比较记录。

- `seconds_by_dispensing_count[k]` 表示恰好 k 台开胶的累计秒数。第 0 项包含转场、进退场和等待。仅凭该项无法判断所有机械臂均静止。
- `simultaneous_windows` 对应全体同时开胶的起止时刻与各臂任务。相邻胶路端点重合时不重复计时。
- `changes` 记录执行臂、次序、运动模式及开始和结束时间的差异。负值表示提前。
- `seconds_saved` 和 `rail_saved_m` 用旧值减新值，正值表示节约。`simultaneous_gain_s` 用新值减旧值，正值表示共同加工时间增加。

进一步核对每臂共同时间表中的 `E1_m`、`J1_rad` 至 `J6_rad`、`tcp_world_*`、`nozzle_world_*`、`event_code` 和 `time_s`。按 `sequence` 排列同一时刻的事件。保留 `run_id`、`assignment_id`、`clock_sha256` 和原始输出。仿真导出用于工程师离线复核，实机跟踪精度与加工节拍待测。

### 实际执行顺序与并行时间

从最终消息 fleet_result 读取 scheduled_assignments 和 execution_metrics。前者按机器人分别给出顺序、胶路、喷口和开关胶时刻，与导出的 task_allocation.csv 对应。后者的 seconds_by_dispensing_count 按同时开胶数量从零开始排列，最后一项为所有机器人同时开胶的时长。部分通过时仅统计已排入的胶路。未形成共同时间表时这两项为空。

使用 --fleet --continue-on-plateau 可在覆盖停滞并尝试联合修复后继续搜索，直到求解完成或达到累计调用预算。续算保持配置一致。时间预算耗尽时先确认上一进程已退出，再增加 --calls 并使用 --resume。每个工站、版本、任务集合使用独立结果目录。

研究分支下载见 [SDK 与源码](https://github.com/zzRakanzz/robot/tree/codex/neural-common-clock)。使用有权限的 GitHub 账号下载。全量仿真结果见下表。

## 整车空目录实验

冻结源码从未使用的结果目录启动，首次连通 153 条，恢复阶段增加 11 条。最终 164 条任务各执行一次，四台机械臂全部回到起始轴位姿。共同时间表中六对机械臂通过离散干涉复核。

| 指标 | 记录 |
|---|---:|
| 仿真完工时间 | 484.198 s |
| 四机同时开胶 | 4.473 s |
| 规划调用 | 356 / 550 |
| 时序网络前向计算 | 4725 |
| 本次求解及导出墙钟时间 | 8.14 h |

实验使用独立源码进程。安装后核对了全部 251 个运行文件的摘要，并执行了 1059 项回归测试。整车实验只覆盖一个已登记车型。计算时间随硬件和工站变化，结果尚未经过实机测试。现场模型、程序、胶路与执行记录由工站提供方单独交接。

