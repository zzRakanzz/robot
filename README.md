# GluePlan SDK：当前开发版入口

当前版本 **0.1.13.dev10**，安装包含算法源码与三组训练权重。已验真实工站为164条完整胶路、500.311997秒。原工程师测试基线0.1.12rc1保留在main；dev9作为上一开发版回退。

| 文件 | 用途 |
|---|---|
| [glueplan_sdk-0.1.13.dev10-py3-none-any.whl](glueplan_sdk-0.1.13.dev10-py3-none-any.whl) | Python安装包 |
| [glueplan_sdk-0.1.13.dev10-source.zip](glueplan_sdk-0.1.13.dev10-source.zip) | 源码、测试、训练入口、文档和合成示例 |
| [SHA256SUMS-0.1.13.dev10.txt](SHA256SUMS-0.1.13.dev10.txt) | 安装包和源码摘要 |
| [ENGINEER_HANDOFF.md](ENGINEER_HANDOFF.md) | 工程师接入、复现与反馈说明 |
| [SDK_REFERENCE_INDEX.md](SDK_REFERENCE_INDEX.md) | 当前版、回退版和基线入口 |

下载wheel后安装：`python -m pip install ./glueplan_sdk-0.1.13.dev10-py3-none-any.whl`。真实几何计算另需匹配平台的NumPy、SciPy、python-fcl；依赖和输入说明见下文。公共仓库不含现场CAD、RAPID及完整已验路线。


## 本次已验整批结果

普通 `Planner.optimize` 与 `Planner.export` 已完成当前真实工站的164条完整路线。末机完工时间从516.3386657988681秒缩短至500.31199695659535秒，减少16.026668842272727秒（3.103906390097013%）。615060次采样机对检查通过，最小机间净距下界为0.007000194907895011米。沿胶轨迹及其持续时间保持不变。

四机共同开胶时间仍为1.7833867460932993秒，导轨总移动量仍为112.2098851307822米。本次改善来自共同时间压缩；学习模型的权重没有重新训练。优化与导出墙钟耗时976.6739494428039秒，不能与500.31199695659535秒的计划加工时间混用。

四机独立及合并CSV均通过列结构、事件顺序和逐行关节—时间曲线检查。合并5毫米路径事件表有109414行；同位置事件、阶段端点和纯旋转采样保留。数据为计划指令，实机测试由工程师继续完成。

这一版集中处理了替代执行臂搜索的轮次分配、安全关胶路径回写、同节拍协同候选筛选、空程变更后配对更新，以及重复时间压缩的数值编码。保持全部原始位置和工艺事件，完整机间检查以实际编码后的时间表为准。已验旧批次可以作为当前输入的上界；新输入按其自身可达候选和路径计算。


## 算法与版本

当前开发版为 **0.1.13.dev10**；工程师正在测试的 **0.1.12rc1／EXE 1.3.9** 保留。桌面候选版1.3.10仍对应516.338666秒方案，尚未替换为本版500.311997秒结果。

SDK包含人工关键决策、接触反馈和时序预约三组已训练权重。时序网络有19013个参数，利用8个相隔100毫秒的指令状态预测300毫秒后的两机干涉风险，对局部释放和等待候选排序。网络排序与实际几何核验在普通调用中联合执行；本版没有重新训练权重。

正常 `optimize` 调用在共同时间修复、关胶路径改善和执行候选扩展之间推进。可达整段路线进入分配，失败反馈给其实际影响的执行臂、喷口、进退场连接或时序预约。缺失执行臂候选在旧分配继续前获得搜索机会；已验关胶前缀先回写连接关系，只有完整路线与共同时间核验通过后才计入覆盖。

同预计节拍的候选仍可比较共同加工时间。关胶运动改变后，为当前指令重新生成加工配对，保留旧观测；重复时间压缩保持全部空间点和开关胶事件。当前164条胶路中163条只有一个已验沿胶执行臂候选，1条有两个；扩大替代执行臂集合是下一步改善工作量分布的重点。候选搜索方向不计作新增已验路线。

接口、已训练模型和续算方式分别见[输入输出](input_output.md)、[时序预约](temporal_reservations.md)、[执行候选扩展](execution_option_expansion.md)及[空程反馈](air_path_feedback.md)。

## 上一开发版与排序对照


同一真实工站、同一164条完整胶路的空程时间重新参数化，已将整批时间从738.387930秒降至572.004045秒，缩短22.53%。它保持既有空间路径与加工轨迹，按关节及TCP速度限制计算空程时间，再重新核验全部机器人对。四台同时开胶仍为1.783387秒；导轨累计运动为112.209885米，本轮时间压缩没有减少导轨距离。

| 同一冻结输入的排序对照 | 时序网络 | 数值排序 |
|---|---:|---:|
| 覆盖胶路数 | 164 | 164 |
| 已验整批时间（秒） | 572.004045 | 572.004045 |
| 新增机器人对几何查询 | 57835 | 60736 |
| 规划核验墙钟耗时（秒） | 558.298 | 695.327 |

网络优先检查最终通过的方案，避免了四个存在实际干涉的初始候选：新增查询减少4.78%，本次配对运行耗时减少19.71%。节拍缩短来自两组共有的时间重新参数化，不能全部归因于网络。这里是一组同输入对照，其他车型和实机数据尚未加入。

上述572秒批次来自冻结的142测试开发源码。该发布版的150项测试还覆盖了可变轴数时间计算、时序反例自动回写和中断后精确续查；对应150测试源码已通过公开`Planner.plan`和`Planner.export`的整批复测，重建相同的164条、572.004045秒指令摘要，四机及合并CSV共84,413条合并路径事件均完成结构与事件顺序检查。0.1.13.dev9统一打包这些源码改进；工程师正在测试的EXE和0.1.12rc1基线保留。共同加工窗口的进一步修复仍在进行。

项目仓库：https://github.com/zzRakanzz/robot

完整工站范本同时提供EXE入口station_manifest.json和SDK入口station.json，共用一份workspace。数据整理工具见examples/prepare_station_inputs.py；它封装已经完成注册的数据，不做自动CAD标定。PVC参考模型可选，工具语义完整的原始RAPID路径可以单独作为工艺来源。

源码目录可直接安装：

```bash
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```

## 安装与快速运行

```bash
python -m pip install .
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

第二种接口的分配估计不会被标成几何通过。必须提供真实的 `static_checker`
和 `pair_checker` 才能执行几何验收；例子中的解析点模型只用于软件测试。
实际 ABB 适配器当前验证的是 IRB4400＋E1。更换机器人类型需要实现并验证模型
适配器；不能据此宣称任意型号均已支持。

## 迭代与结果复用

保留整个工站结果目录、输入清单与 SHA256，包括后续生成模式所在的`paper_mode_feedback/provider.json`；只复制单个批次子目录不足以续算。模型、坐标、轨域、原始胶路、TCP 和时间表
分别绑定，不能用旧车型的通过标志覆盖新输入。`process_policy.assess_reuse`
提供细分依赖检查，未改变的实体检查结果可以复用，TCP 或时序变化只失效其
依赖层。该策略接口提供恢复候选，不会用神经网络分数取代实际碰撞检查。

SDK 包含已训练的喷口/相对方向先验、接触动作排序权重、时序预约网络和相对
绕行形状库。时序预约网络在此前完成离线训练，本版三组权重均保持不变。源车型 CAD、RAPID、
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






