# 多机候选路线的逐轴筛选

`Planner` 的 `reachable_modes` 入口接收调用方已生成的整段加工轨迹和关胶转场。导轨长度、轴限速或机器人数量变化后，按新工站的轴定义重新筛选候选，再分配任务。若一条胶路有多个可选执行臂，某个候选越界只会淘汰该候选，其他执行臂仍可参与分配。

本页适用于 `glueplan_station/v1` 的 `reachable_modes` 后端及 `glueplan_reachable_modes/v1` 任务文件。ABB 工站使用独立的 `abb_station` 后端。更换车身、工具或臂型时，调用方需提供匹配当前几何的候选、转场和核验回调。这一入口不从 CAD 生成逆解。

## 输入与单位

每台机器人独立声明 `initial_q`、`axis_bounds`、`axis_speed_limits` 和所在侧 `side`。轴向量均按相同顺序排列，轴数由该机初始状态长度决定。保留字段名 `q7`，每行的轴数可以因机器人而异。

| 轴下标 | 物理量 | 位置和上下界 | 速度上限 |
|---|---|---|---|
| 0 | 直线外轴 | m | m/s |
| 1 到末轴 | 转动关节 | rad | rad/s |

使用各机登记的局部外轴坐标。沿车身分开的两段轨道应分别设置各自的上下界，且每台机器人始终使用自己的区间。不同零点下数值一致也不能据此认定两台机器人的世界位置一致。距离、方向与实体干涉由工站几何回调判断。

加工候选的 `process` 和每条转场都需要 `q7` 与 `time_s`。相对时间从零开始，严格递增，单位为秒。转动关节逐段按输入的实际转角计算，跨越角度表示边界时应在生成候选时展开角度。程序不擅自选择最短旋转方向。

## 分配与核验

1. 先检查输入结构。初始姿态越限、轴数错误、负限速或零限速、时间不递增、重复标识、显式声明的转场端点与对应轨迹不一致等均会阻止导入。修正输入后重新建立 `Planner` 会话。
2. 对每条加工候选和每条进场、转场、退出轨迹逐轴检查。第 i 个节点必须在登记闭区间内。相邻两节点的速度按 `abs(q[i] - q[i-1]) / (t[i] - t[i-1])` 计算，速度比较允许相对误差 `1e-12`。该值对应分段线性插值。加速度、冲击和控制器插补后的速度峰值需要单独评估。
3. 只把通过轴限制的路线交给分配器。加工候选还需符合已有的整段证据要求。原始指令、时长与工站标识保持不变。缺少转场时，分配器可以估算时长下界，拼接时仍报告缺口，不补造运动指令。
4. `unresolved_task_ids` 指本次选择中尚未分配的任务。`missing_connections` 记录拼接中缺少的转场或退出。任一项非空，整批均无法获得 `accepted=True`。可补充候选后重新运行，也可明确选择已具备完整路线的任务子集重新分配。
5. 对已拼接的完整计划调用 `verify` 并提供 `static_checker` 和 `pair_checker`。逐轴筛选不证明与车身或其他机器人无干涉。回调验收只覆盖本次采样，实机控制器认证另行完成。

## 如何区分单向连接、任务争用和时序冲突

设甲臂加工 B 后只能经 A 返回，乙臂可直接加工 A 并返回。独立看 A 和 B 都能到达。如果先把 A 分给乙臂，甲臂会失去回程。分配器以每个整段加工候选为节点，按转场方向、机器人和首末轴位连边。从初始轴位正向查进场，沿反向图查回程。若存在可往返的替代候选，暂缓单向候选。同一任务只能加工一次。此例中甲臂可依次加工 B、A 再返回。单独选择 B 时，算法不会擅自开启 A 的加工过程。

首先考虑完整链覆盖的任务数量，再比较末机回位时间、对侧工作区重叠及空程导轨位移。已有完整连接且超过 12 条任务时保留局部改序结果。出现缺口时可搜索其他执行臂与顺序，最多展开 `max(512, 120000 // max(1, n))` 个前缀，n 为有沿胶候选的任务数。大批次不保证全局最优。若使用 `pair_feedback`，返回 `blocked` 时可提供严格晚于当前时刻的 `release_after_s`。每次延后都重新检查其他机械臂的预约。回调影响加工时段的选择，完整避碰仍由 `verify` 检查。

| 分配结果字段 | 含义 |
|---|---|
| `directed_route_search.missing_directions` | 缺少进场或回程的候选，可能已有其他机械臂接替 |
| `directed_route_search.closed_task_ids` | 能组成完整往返链的任务，尚待几何核验 |
| `directed_route_search.truncated` | 本次搜索是否因前缀预算结束。值为 false 也不说明遍历了所有工艺姿态 |
| `unresolved_task_ids` | 当前输入中仍缺少完整执行链的任务。可补充转场、换喷口或换臂候选后重算 |

部分覆盖时，`reachable_modes` 保留找到的完整链。若没有一条完整链，`robot_chains` 可能包含定位缺口用的片段，`assigned_task_count` 按可返回的任务计算。ABB 后端还可将缺失连接交给后续几何规划器，保留其补路请求。

用 `python -m unittest discover -s tests -p "test_directed_allocation.py" -v` 复现定向连接、改派、部分覆盖和预约推迟测试。

## 如何定位失效候选

在 SDK 根目录使用已安装的 `glueplan` 运行下列示例。

```python
from glueplan import Planner

with Planner("examples/synthetic", results_dir="runs") as planner:
    report = planner.validate()["model"]["axis_screen"]
    for issue in report["rejected"]:
        print(issue)
    allocation = planner.allocate()
    print(allocation["directed_route_search"])
    plan = planner.plan(allocation)
    print(plan["unresolved_task_ids"], plan["missing_connections"])
```

`axis_screen` 也保留在分配结果及计划导出的 `result.json` 中，路径为 `allocation.axis_screen`。统计范围是整个输入候选集，即使本次仅选择部分任务。总数见 `mode_count`、`transfer_count`，通过轴限制的数量见 `passing_mode_count`、`passing_transfer_count`。一条通过轴限制的转场仍需要匹配本次选定的起止姿态才可用于拼接。

`rejected` 为每条被淘汰的轨迹保留首个违规样本。加工记录带 `mode_id` 与 `task_id`，转场记录带 `proposal_id`、`source_task_id` 与 `target_task_id`。两类记录均含 `robot_id`、从零起算的 `axis_index` 和 `sample_index`、相对时刻 `time_s`、测量值 `value` 及 `unit`。位置越界的 `reason` 为 `axis_bounds`，附 `bounds`。速度越限的 `reason` 为 `axis_speed`，附 `limit` 和 `duration_s`，样本下标指向该段终点。

## 合成回归结果

下列三组均基于 `examples/synthetic` 的 4 台简化机器人、8 个任务。每组只改变表中一项。统计的是分配与轨迹拼接，未用于说明真实车型的几何覆盖率。

| 条件 | 通过轴限制的加工候选 | 通过轴限制的转场 | 已分配任务 | 拼接缺口 |
|---|---:|---:|---:|---:|
| 原始输入 | 16 / 16 | 80 / 80 | 8 / 8 | 0 |
| 将 robot_1 外轴上界由 3.2 m 改为 0.26 m | 14 / 16 | 66 / 80 | 8 / 8 | 0 |
| 将 robot_1 外轴限速由 0.35 m/s 改为 0.175 m/s | 16 / 16 | 60 / 80 | 8 / 8 | 0 |

回归测试另覆盖 1、2、3、5 台机器人名单、不同轴数、关节中间点超速、缺失退出及部分任务无解。运行 `python -m unittest discover -s tests -p "test_candidate_axis_limits.py" -v` 可复现。

单机输入没有机对，仍须提供车身与自碰检查 `static_checker`。多机还须提供 `pair_checker`。按共同时间从早到晚遍历，每台机器人保留上次读取的指令位置，同一时刻取最后一次状态变化后的姿态。先完成的机械臂留在末位继续参与其他机械臂的核验。CSV 和计划中连续开胶的阶段名为 `dispense_move`。
