# 工程师接入与版本选择

## 首次联调

1. 保留当前工程师联调环境，另建 Python 环境安装本开发包。以 [README](README.md) 中的版本核对命令确认宿主应用调用的实际路径。
2. 在模型准备阶段录入工件坐标、基座、六关节轴向与零位、外轴端点、停车姿态及喷口。导入时提交已登记工站。新车型使用独立目录。每臂仅在各自区间内滑动，能否承担对侧前后区胶路由完整路线决定。
3. 先执行空目录求解，观察最后一行的已请求数量、共同复核结果与待解任务。若用显式子集测试，完成该子集只代表子集通过。
4. 对已导出的时间表选择是否进一步调时。开发版输入从 `Planner.export` 产生，无需制作独立 ZIP。软件默认保留原时间表。切换车型、导轨或喷口后使用新的求解会话。

## Python 接入

```python
from glueplan import Planner, import_station

station = import_station("station.zip", extract_to="work/input")
with Planner(station, results_dir="work/results") as planner:
    batch = planner.solve_fleet(
        use_motion_shapes=False, settings={"online_connection_rank": True},
        continue_on_plateau=True, progress=print)
    if batch["joint_verified"] and batch["verified_count"] == len(batch["allocation"]["requested_task_ids"]):
        planner.export(batch, destination="work/output")
        paired = planner.retime_fleet("work/output", destination="work/paired",
                                     max_trials=48, progress=print)
        print(paired["execution_metrics"])
    else:
        print(batch["status"], batch.get("pending"))
```

原生工站包、输出目录和工作缓存应分别存放。调时可在独立的新会话运行，只需重新加载相同工站并指定原生导出。每次写入新的空目录。

# 多机器人连续涂胶研究版交接指南

## 1　选择程序和工站

| 入口 | 对应验证范围 |
|---|---|
| [工程师主分支](https://github.com/zzRakanzz/robot/tree/main) | 已交接的 0.1.12rc1，保留已有工程师联调基准 |
| [研究分支](https://github.com/zzRakanzz/robot/tree/codex/neural-common-clock) | 本地候选版本与远端分支可能不同，使用前核对版本与文件摘要 |
| [历史整车对照](https://github.com/zzRakanzz/robot/tree/56c090a58188ad3f544066b384331781be08f51e) | dev11 的 394.634 秒来自 164 条已有路线的仿真续算 |

请在测试报告中注明代码版本、工站、胶路范围及是否复用了已有结果。主分支仍为工程师联调基线。开发分支更新不改变已交接的 EXE 或内嵌 Python 环境。请把原始 CAD、位姿、工艺程序与控制器资料留在团队的受控目录。

### 受阻首点和沿胶起算点

同一条胶路可以从不同点开始求逆解。若起算点在中部，规划器会分别向两端生成关节轨迹，再按原有胶路方向排列。遇到局部首点受阻，先按原顺序作小幅调整。第一分支优先试 24 个扩大动作，随后用网络分数交错检查同组分支。换起算点仍未解开时，再尝试相同目标下的其他初始姿态。每次留给后续核验的是一条连续轨迹。

查看恢复日志中的 goal、branch_stats.seed_queries、first_hit 和 stage。superseded 代表同一胶路的其他方案已获采用，相关查询计入工作量。区分第一处可行、整条沿胶可行、已连接进退场与四机复核通过四个阶段。整车耗时应从完整求解输出读取。与其他版本对照时，请使用同一份工站输入和分开的空结果目录。

### 首次求解与恢复

使用宿主软件实际调用的 Python 环境。用 `python -c "import glueplan;print(glueplan.__version__,glueplan.__file__)"` 确认使用 0.1.13.dev45。以下命令在源码根目录执行。示例假设车身纵向中面为世界坐标 Y=0 m。

```powershell
python examples/solve_station.py station.zip results/run01 --extract-to inputs/car01 --fleet --online-connection-rank --continue-on-plateau --plane-y 0 --export exports/run01
python examples/solve_station.py inputs/car01 results/run01 --fleet --online-connection-rank --continue-on-plateau --resume --plane-y 0 --export exports/run01
```

第二行仅在原进程退出并且需要恢复时执行。保留整个结果目录和原始工站目录。可通过 `--calls` 指定累计调用预算，预算耗尽后可增加。每轮成功保存时，宿主软件从标准输出读取 fleet_coverage 消息，使用 completed 和 total 展示连通进度。只有 fleet_result 消息中 all_active_complete 为真才接收全工站导出。指定 --tasks 时，complete 只对应所选范围，恢复时需重复原任务列表。进程退出码 0、目录导入成功或本轮尚无完整连接均不表示全批通过。

每个任务只允许一个进程写入。工站、导轨或胶路变化时使用新的输入目录与空结果目录。若需要验证无历史路线的求解能力，请保留输入包摘要、冷启动日志与所用版本，并关闭运动模板。上面的 --fleet 命令已关闭运动模板。

### 进度、终态与导出

当初始路线为零且已产生沿胶候选时，保留非零的 entry_budget 和 max_trials 才能从待机位置恢复。若直接调用 Python，请显式传入 entry_budget=12000，按工站登记值传入 reflection_plane_y_m，并使用 use_motion_shapes=False 关闭历史模板。该预算用于搜索入口，消耗量受几何难度影响。

| 消息或字段 | 宿主软件应显示的内容 |
|---|---|
| fleet_coverage | 本轮已贯通胶路数 completed / total |
| fleet_passage_progress | task_id 的同一穿窗连接仍有进展。显示已核验段数 edges / path_edges 和续查序号 extension。不要将局部进度记作已完成胶路 |
| fleet_transition | 连接搜索停滞，进入联合修复 |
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

### 穿窗路径的续查条件

单臂贯通数暂时不变时，几何层与分配层共同读取同一候选的已验连续段数。仅当当前胶路已有沿胶解、路径标识与尝试序号保持一致、已验段数增加且总预算还有余量时保留续查机会。普通续查至多两轮。如果剩最后一段且前两轮持续推进，允许再检查一轮。更换候选时独立计量。完整进退场、机器人间净距和时间表仍按原标准核验。

每轮先写入检查点与操作日志，再报告穿窗进度。`--calls` 为累计上限，这条规则不会增加该值。不同版本的求解器使用各自的结果目录。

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

## 恢复胶路与最终归属

恢复胶路时沿用原任务分配的对侧约束。执行臂以实际开胶事件为准。对完全位于一侧的胶路，对侧的前臂和后臂都可参加求解，具体取决于各臂导轨行程、进退场通路和共同时间表。跨中线的胶路保持整段，由一台机械臂执行。

`opposite_side_required` 使用工站登记的车身中面、分类带、原胶路全部空间点和基座位置。镜像起点只提供求解初值。若允许执行臂均无可接入路径，保留 `pending`。`geometry_feasible` 可用于单独的几何对照。切换约束、基座或求解器后请新建结果目录。

批次修复返回的 `ownership_summary` 记录 `mode`、`constraint_id`、`checked`、`cross_side`、`mixed`。分别表示约束模式、约束标识、已排入时间表的胶路数、严格对侧执行数及跨中线或中带胶路数。恢复断点与终表均检查实际执行臂。`SAME_SIDE_FORBIDDEN` 表明执行臂归属不满足该批次登记约束，几何净距不能替代归属检查。

本地源码通过历史归属复查。新版本整车独立求解及真实设备试验仍待完成。工程师联调包的版本以包内清单为准。


## 关胶轨迹的利用与时序网络输入

同一工站中，对侧机械臂回到待机位的关胶段提供一条候选通路。程序依据各自基座、外轴方向和边界折算姿态，只对空程做局部修正。每次接通后，在同一台机械臂的关胶运动中搜索相邻胶路的切入点。七轴邻近度用于提出候选，实际速度、单机几何及其余机械臂的时序约束决定能否插入。执行臂仍由原始胶路位置与站位确定。

时序模型对每台机械臂使用工站登记的初始关节位置、导轨方向及工具。截取局部片段时保留这一参照，实际轨迹仍使用原坐标。预测用于排列调时尝试。保留任务与执行臂、开关胶时刻及双臂净距记录，便于复核。

短导轨复盘从已有轨迹出发，研究取得新入口后能否接通邻近任务。验证从零求解须使用新的空结果目录，不向其中复制复盘中的指令或候选。工程师联调包使用单独冻结的求解器。

## 两臂共同调整关胶等待

`Planner.solve_fleet` 在共同时间表通过复核、请求范围内没有待补任务时，调用 `optimize_verified_clock`。空程重排结束后，`align_paired_waits` 选择两台各有至少两段可移动作业的机械臂。它只调整无任务绑定且关节保持不动的等待。每个作业段内部的轴位、速度、喷口、任务归属和开胶时长随整段平移保持不变。其他机械臂暂按原时间表执行。

两臂轮流提供参考时差，另一臂利用动态规划在相邻等待允许的范围内选择偏移量。时间网格用于候选排序，实际收益按开关胶事件的精确时刻计算。候选须增加全体共同开胶时间，且末机完工时间不得晚于调整前。某机对净距不足时，算法保留冲突姿态，在其他候选中重新计算该姿态出现时对方的位置，排除仍有干涉的候选。时序模型只在已有冲突且收益接近时重排候选。进入核验的方案先经过 250 ms 和 50 ms 两轮筛查，随后检查所有指令节点与间隔不超过 5 ms 的中间点。完成任务后停驻的机械臂也参与检查，默认机间净距为 7 mm。

若两臂调整成功且最后完工的机械臂有一段可释放的起始等待，再尝试提前启动该臂。这一步可用部分新增的共同开胶时间换取更短的加工周期，但最终共同开胶时间不得低于本阶段输入值。没有通过复核的调整方案时沿用原时间表。后续整车求解还会调整作业顺序和任务归属，应以最后的 `execution_metrics` 判断整批结果。

### 从工站重新求解

```powershell
python examples/solve_station.py station.zip results --fleet --extract-to station_unpacked --online-connection-rank --continue-on-plateau --max-trials 48 --export exports
```

使用已经注册的 ABB 工站 ZIP 和独立的空结果目录，解包和导出目录也须为空。先确认使用本次源码安装的 SDK。默认 `max_trials=32`，可在 `Planner.solve_fleet(..., max_trials=48)` 或命令行显式修改。两臂调整阶段的所有机对合用一个候选复核上限，之后提前启动使用同值的独立上限。设为 48 时，每阶段最多复核 48 份时间表，不含候选打分、局部净距探测和其他规划阶段。设为 0 会跳过两臂时差搜索，也会影响整车求解中其他使用该预算的步骤。

### 单独复核已有批次

在同一登记工站中对已有完整批次做联合调时。该步骤保留执行臂、喷口、胶路顺序和运动路径，只改变关胶等待。完整求解已包含等待调整。复核用于比较候选或模型排序的实际影响，已有足够好的时间表时允许无变化。

输入采用本版 `Planner.export` 的原生目录。保留同一次导出的 `计算来源.json` 和 `fleet.json`。工站身份由加载了实际物理组件的场景标识和规划参数标识共同确定。程序核对任务集合、每条胶路的开胶事件、机器人名册、原时间表文件摘要以及所有机对的复核记录。任务集可为明确选择的子集，相应的完整性只针对该请求。存在待解决任务、缺少复核资料或工站不一致时，不能进入调时。

```powershell
python examples/retime_verified.py station_unpacked exports new_clock --results work/neural --max-trials 48
python examples/retime_verified.py station_unpacked exports control_clock --results work/numeric --numeric --max-trials 48
```

若从工站 ZIP 调用，将首参数换为 `station.zip`，并加 `--extract-to 新的空目录`。输出目录须为空，两个命令分别使用同一原始输入。命令完成后查看各自输出中的 `fleet.json`、`task_allocation.csv`、分机时间表和路径事件。

```python
from glueplan import Planner, import_station

station = import_station("station_unpacked")
with Planner(station, results_dir="work/api") as planner:
    result = planner.retime_fleet("exports", destination="clock_api",
                                  max_trials=48, neural_ranking=True)
    print(result["execution_metrics"])
    print(result["retiming"])
```

对比两组的 `retiming.parent_fleet_sha256`、`solver_sha256`、`max_trials` 和 `forward_calls`，再比较 `execution_metrics.makespan_s` 和 `execution_metrics.simultaneous_all_s`。关闭排序时仍进行相同的几何复核。只有在共同时间核验通过后才接纳改动。若无改善，`retiming.changed` 为 false，保留原指令及复核记录。此实验复用了已验空间路径，须与空目录求解分开报告。

| 记录 | 含义 |
|---|---|
| `paired_waits[].arms`、`offsets_s` | 两台机械臂及每段相对原始时刻的偏移量，单位秒 |
| `offered`、`screened`、`filtered` | 纳入排序的候选数、进入两臂候选复核的次数、通过冲突位置复查排除的数量 |
| `probes`、`conflicts` | 局部净距试算次数、冲突机对及时间和距离 |
| `forecasts`、`changed` | 获得有效预测的次数、预测改变首选候选的次数 |
| `before_s`、`after_s`、`final_s` | 本阶段输入、两臂调整后和尝试提前启动后的全体共同开胶时间 |
| `critical_launch` | 提前启动成功时记录机械臂及调整前后的起始等待时长 |

没有符合条件的机对时可以没有 `paired_waits` 记录。某机对只有尝试统计、没有 `offsets_s`，表示没有采纳该机对的调整。调时后重新生成分配表、时间表、七轴指令和开关胶事件，原批次保持不变。
