# GluePlan SDK

[安装包](glueplan_sdk-0.1.13.dev11-py3-none-any.whl) · [含训练、测试与示例的源码](glueplan_sdk-0.1.13.dev11-source.zip) · [校验值](SHA256SUMS-0.1.13.dev11.txt) · [版本索引](SDK_REFERENCE_INDEX.md) · [工程师指南](ENGINEER_HANDOFF.md)

本分支供算法对比。请在独立环境安装 `python -m pip install ./glueplan_sdk-0.1.13.dev11-py3-none-any.whl`。下文源码安装及示例命令在解压源码后的根目录执行。真实工站需另备几何依赖和已登记的输入包。

## 当前结果与版本选择

本开发版为 **0.1.13.dev11**。工程师主分支保留 `0.1.12rc1` 和 EXE 1.3.9 的测试基线。以下数据为仿真续算。安装包只包含算法和模型，不含现场数据或预置的整车结果。

| 同一批 164 条胶路 | 整批回位 / s | 至少三机同时开胶 / s | 四机同时开胶 / s | 导轨总行程 / m |
|---|---:|---:|---:|---:|
| 已发布开发版 dev10 | 500.312 | 未在本表统计 | 1.783 | 112.210 |
| 联合调整回位 | 408.240 | 13.842 | 7.581 | 109.740 |
| 联合调整关胶转场 | 404.384 | 15.227 | 7.581 | 109.740 |
| 再分配关胶等待 | 404.384 | 15.976 | 9.773 | 109.740 |
| 首次同步提前 | 401.495 | 15.976 | 9.773 | 109.740 |
| 按各臂可用转场时间选段 | 398.588 | 15.976 | 9.773 | 109.740 |
| 联合缩短等待与运动 | **394.634** | **15.976** | **9.773** | **109.740** |

真实车身数据来自 Hercules 闭门工站。整批时间从第一台启动算至最后一台回位。仿真在既有方案上续算，相对开发版缩短 21.12%，包括换臂、换序、重新分配等待和关胶运动调速的共同收益。最后一轮将 R12、R22 的等待各缩短 3.954 秒，R11、R21 通过调整关胶运动速度取得相同提前量。57 条胶路提前，各级共同开胶时长和导轨总行程保持不变。

整批结果按 154,049 个时刻复核六组机对，共 924,294 项。其中沿用相同前段的 475,254 项，重新计算 449,040 项。采样净距下界为 7.002 mm。该结果只用于离散仿真比较。

按[接手与比较指南](ENGINEER_HANDOFF.md)核对工站输入和训练范围。在本项目源码目录中执行 `python examples/compare_schedules.py 原导出目录 新导出目录 比较结果.json` 可比较同一工站两次核验通过的时间表。

- [共同关胶转场调速与干涉反馈](shared_gap.md)说明 `air_paths` 优化阶段怎样查找空闲时段、计算各臂转场余量，以及在机间干涉后缩小提前量。

- [关胶等待的分段调时与时序网络选点](split_reservations.md)说明如何从一次已验结果调用 `Planner.optimize`，以及怎样核对时间表、神经排序和几何检查。

- 在 `Planner.optimize` 返回的 `cycle_optimization.scope` 中查看本次求解动作。详见[关胶转场的联合优化与几何复核](paired_windows.md#同时调整两台机器人的关胶转场)。
- `task_allocation.csv` 中的实际计划时刻与 164 组开关胶事件逐一吻合。29 个导出文件包含四机运行记录，合并 5 mm 数据有 173,489 行，包含 3,018 条事件。计划时间与控制器实测时间分开记录。
- 时间表出现干涉时，可在[共同时间修复说明](neural_common_clock.md)中查看调时动作、冲突进度复查和网络排序的含义。仅通过局部检查的结果还需整批核验。
- 机器人数、轴限和导轨行程改变时，`reachable_modes` 先筛选整段候选和转场，再检查每台机械臂能否按指定方向进场、连续转场并返回初始位置。读取 `allocation["directed_route_search"]["closed_task_ids"]` 查看有完整连接的任务。参见[输入约定与可复现实例](candidate_axis_limits.md)。调用方需提供运动候选及几何检查。真实 CAD 求解目前验证了 ABB IRB4400＋E1。
- 目前的 399 项软件测试覆盖 1 至 5 台机器人名单、混合轴数、导轨编码方向、轨迹连接、计划核验和导出等。跨车型泛化、控制器加速度、跟踪精度及实机节拍待实测。

## 网络训练和核验

人工关键决策、接触恢复及时序预约有独立训练入口。网络负责候选排序，几何检查决定能否采用。局部试验中，网络对 64 组有解的移时方向选中 52 组最小可行改动，几何规则选中 41 组。另两组 40 和 252 种调时方案上，复查原失效时刻和匀速外推分别耗时最短。当前联合转场的节拍收益来自对开胶区间的联合选择，未更换网络权重。

[任务换序与机对复核](paired_windows.md) · [时序特征和训练](temporal_reservations.md) · [人工关键决策学习](training_geometry_policies.md) · [受阻后扩展执行模式](execution_option_expansion.md)

点击[安装与快速运行](#安装与快速运行)了解基础调用。需要直接接入规范化工站时查看[真实工站 API](#真实工站-api)。


## 执行与训练

`Planner.allocate` 将整段可达性与相邻转场纳入分配。`Planner.plan` 继续生成缺失轨迹，检查初始位、进退场、加工和机间干涉。`Planner.optimize` 在已有共同时间表上调整时序、转场和执行选项。已验方案可作为同一输入的上界。

| 模型 | 作用 |
|---|---|
| `tool_direction_ranker.npz` | 从人工动作学习喷口和相对方向的候选顺序 |
| `air_feedback_ranker.npz` | 以核验反馈选择局部接触恢复动作 |
| `temporal_ranker.npz` | 从 8 个历史时刻预测 300 ms 后的机间风险，参与时序预约排序 |
| `shift_priority.npz` | 用局部几何与时间卷积对相邻等待之间的移时动作排序，选择优先复查时刻 |

源代码包的 `training` 目录提供几何策略、时序预约和调时动作训练入口。Python 安装包携带推理权重。相比 dev10，前三组权重保持不变，新增调时排序权重。原始示范、车型数据和训练语料由数据持有人管理。

在同一车型的分区留出实验中，重新训练的喷口模型首选正确 116/164 次，训练频次先验为 118/164 次。保留原喷口权重。时序预测、加速求解和缩短仿真加工时间是不同指标。本次最后 3.954 秒的收益来自联合缩短等待与调速。

## 安装与快速运行

```bash
python -m pip install ".[test]"
glueplan examples/synthetic --action allocate
python -m unittest discover -s tests -v
```

合成例子实际运行产品中的 `coupled_task_allocation.plan_reachable_tasks`。
它包含 4 台抽象机器人、8 条任务和明确的可达候选；不是车身实验成绩。
基础安装不加载 CAD，不要求 NumPy。真实 ABB 工站计算安装几何和导出依赖：

```bash
python -m pip install ".[geometry,export,solver]"
```

几何后端需要 NumPy、SciPy 和 `python-fcl`。`python-fcl` 还依赖匹配平台的
FCL/libccd/OctoMap 原生库；Linux 通常更容易部署。Windows 若没有对应 Python
版本的轮子，使用现有经过测试的几何运行环境，或从源码构建依赖。
SDK 不携带第三方二进制库。Parquet 导出需要 PyArrow。
已存在的合格依赖目录可通过 `Planner(..., dependency_paths=[...])` 显式指定；
不会继承其他应用的 `PYTHONPATH`。该列表属于调用方运行环境，不从工站 ZIP 自动读取。

## 真实工站 API

准备规范化工站目录；格式见 [输入输出接口](input_output.md)。

```python
from glueplan import import_station, Planner

station = import_station("station.zip", extract_to="workcells/car_A")
with Planner(station, results_dir="results/car_A") as planner:
    catalog = planner.catalog()
    allocation = planner.allocate()  # 先考虑可达候选，缺失候选会进入生成流程
    result = planner.plan(allocation, progress=print)
    # 未完成时保存的 run_id、assignment_id 和结果目录用于下一轮继续。
    if result.get("joint_verified") and result.get("accepted"):
        exported = planner.export(result, destination="exports/car_A/run_001")
```

也可以直接对现有规范化 `workspace` 目录调用 `import_station`，此方式只读其输入，
不复制数模，也不在原应用目录写入清单。

`plan` 与 `verify` 在真实后端共用分层生成和几何核验流程。`verify` 是实际后端
续算调用，不是给调用者的字典补一个“通过”标志。`optimize` 调用产品的节拍
优化入口。默认不为长计算设置硬超时；可显式传 `timeout_s`。超时会停止该
会话的工作进程，磁盘检查点仍保留，重新打开会话后可继续。

一个 `Planner` 实例绑定一个工站和独立工作进程。切换车型时创建新会话，避免
不同场景共享全局坐标、工具或版本状态。多个会话使用不同结果目录。

## 两种输入层次

| 后端 | 输入 | 能力 |
|---|---|---|
| `abb_station` | 真实规范化 CAD、六轴 ABB＋导轨、喷嘴、胶路、约束和已有证据 | 实际候选生成、分配、规划、原始几何核验、节拍优化和详细事件导出 |
| `reachable_modes` | 调用方已提供的整段路线、转场和候选证据 | 通用轴数/机器人数量的分配、指令拼接、几何回调核验；不自行从 CAD 求逆解 |

第二种接口的分配估计不会被标成几何通过。需要提供 `static_checker` 做静态核验。
多机工站还需提供 `pair_checker`。例子中的解析点模型只用于软件测试。
实际 ABB 适配器当前验证的是 IRB4400＋E1。更换机器人类型需要实现并验证模型
适配器；不能据此宣称任意型号均已支持。

## 迭代与结果复用

保留整个工站结果目录、输入清单与 SHA256，包括后续生成模式所在的`paper_mode_feedback/provider.json`；只复制单个批次子目录不足以续算。模型、坐标、轨域、原始胶路、TCP 和时间表
分别绑定，不能用旧车型的通过标志覆盖新输入。`process_policy.assess_reuse`
提供细分依赖检查，未改变的实体检查结果可以复用，TCP 或时序变化只失效其
依赖层。该策略接口提供恢复候选，不会用神经网络分数取代实际碰撞检查。

SDK 包含已训练的喷口/相对方向先验、接触动作排序权重、时序预约网络和相对
绕行形状库。时序预约网络在此前完成离线训练，另有调时动作网络用于候选排序。源车型 CAD、RAPID、
人工绝对姿态和完整已验轨迹不在软件包中。

## 实机接入

导出是计划的时间、关节、TCP、喷嘴选择和开关胶标志；不直接驱动控制器。
当前没有 ABB EGM/RAPID 程序下发、真实 IO 回读、动力学验收或控制器认证。
交接人员应实现控制器适配层，完成坐标与 TCP 标定、关节顺序、外轴零点、
速度/加速度限制和开关胶时序核对后开展真机实验。输出中的
`real_gun_io_observed=false` / `controller_certified=false` 必须保留。

详细说明见 [接口文档](input_output.md)、[开发与测试](development.md)
和 [第三方边界](THIRD_PARTY_NOTICES.md)。

## 关胶转场优化

公共函数 `optimize_air_path` 对原始关胶轨迹提出定向捷径；必须提供实际的
`duration_for` 和 `verify_edge` 回调。沿胶点、开关胶和实体换枪边界由调用者以
`protected_indices` 保护。`shortest_retained_air_path` 只连接调用者提供的、
带当前静态证据的运动边，可显式增加导轨位移代价。

两者都返回优化候选，保持 `accepted=false`、`joint_verified=false`。
静态捷径通过后仍须重新检查共同时间中的全部机器人组合。不会把单机节省的
秒数直接当作整批节拍改善，也不会自动替换当前 EXE 的已验时间表。
