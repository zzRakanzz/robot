# 当前开发版使用入口

本分支`codex/neural-common-clock`提供 **0.1.13.dev9**：整批空程时间重新参数化、学习释放排序和实际时序反例闭环。工程师正在测试的0.1.12rc1基线保留在[main](https://github.com/zzRakanzz/robot/tree/main)，EXE尚未替换。

| 内容 | 文件 |
|---|---|
| 当前算法安装包 | [dev9 wheel](glueplan_sdk-0.1.13.dev9-py3-none-any.whl) |
| 完整源码、训练与测试 | [dev9源码](glueplan_sdk-0.1.13.dev9-source.zip) |
| 安装和源码一致性 | [安装测试](PACKAGE_VALIDATION.json) |
| SDK公开接口整批复测 | [整批规划与导出](REAL_STATION_VALIDATION.json) |
| 同输入网络排序对照 | [配对实验](TEMPORAL_ORDERING_BENCHMARK.json) |
| 工程师交接 | [交接与版本选择](ENGINEER_HANDOFF.md) |
| 文件摘要 | [SHA256](SHA256SUMS-0.1.13.dev9.txt) |

```bash
python -m pip install ./glueplan_sdk-0.1.13.dev9-py3-none-any.whl
```

150项安装测试通过，140个引擎文件与源码一致。真实工站164条胶路的已验计划为572.004045秒，四机共同涂胶1.783387秒。网络排序与数值排序得到相同节拍；单次配对实验中网络减少4.78%新增机对几何查询和19.71%墙钟耗时。后续仍需改善四机共同加工，不能用“全覆盖”代替充分并行。

# GluePlan SDK

当前源码为 **0.1.13.dev9 开发版**；已验交付基线为 **0.1.12rc1**。19013参数时序预约网络已接入普通共同时间修复，并统一初次核验、续算、节拍优化和空程变更后的候选排序。网络利用8个相隔100毫秒的指令状态预测300毫秒后的干涉风险，对局部修复候选排序；空程提速后的初始释放候选结合预计完工时间与风险排序。网络排序前移至驻留几何筛查之前，先检查选中的候选，最后执行完整几何复核。共同开胶不足的短周期候选保留较早启动，在实际开胶前关胶节点对齐局部加工窗口，再交给几何检查和学习时序修复。执行模式优化阶段不再依赖空程捷径先取得改善；已有模式持续受阻时仍可计算缺失的执行臂模式，生成新路径后再更新分配。调用证据与真实整批结果分别记录，未产生更优整批方案时保留原已验时间表。

当前局部预约修复能够探测实际冲突位置的释放时间，并把目标加工前已有的关胶等待前移，保留后续加工时刻和总等待量。候选来源之间按已服务次数、预计完工时间和网络风险排序，避免生成编号压过节拍目标。每个新时间表仍需检查驻留、恢复运动和全部机器人组合。

0.1.12rc1交付基准批次为164条、782.918124秒、导轨累计112.997219米，四机共同开胶1.783387秒。该批次已完成整批核验，软件、SDK和事件数据按同一指令摘要集成；这些数值不作为本次新增网络排序的节拍收益。方法见[时序预约学习](temporal_reservations.md)、[执行候选扩展](execution_option_expansion.md)和[空程反馈](air_path_feedback.md)。

另有781.888386秒的新分配候选通过核验，但四机共同开胶为0秒，保留为比较结果。当前默认批次采用保留共同加工时段的782.918124秒方案。所有时间均为计划仿真时间，真实工站数据通过私有渠道提供，公共仓库只包含算法、学习权重、示例和文档。

## 本版整批核验与排序对照

同一真实工站、同一164条完整胶路的空程时间重新参数化，已将整批时间从738.387930秒降至572.004045秒，缩短22.53%。它保持既有空间路径与加工轨迹，按关节及TCP速度限制计算空程时间，再重新核验全部机器人对。四台同时开胶仍为1.783387秒；导轨累计运动为112.209885米，本轮时间压缩没有减少导轨距离。

| 同一冻结输入的排序对照 | 时序网络 | 数值排序 |
|---|---:|---:|
| 覆盖胶路数 | 164 | 164 |
| 已验整批时间（秒） | 572.004045 | 572.004045 |
| 新增机器人对几何查询 | 57835 | 60736 |
| 规划核验墙钟耗时（秒） | 558.298 | 695.327 |

网络优先检查最终通过的方案，避免了四个存在实际干涉的初始候选：新增查询减少4.78%，本次配对运行耗时减少19.71%。节拍缩短来自两组共有的时间重新参数化，不能全部归因于网络。这里是一组同输入对照，其他车型和实机数据尚未加入。

上述572秒批次来自冻结的142测试开发源码。当前源码的150项测试还覆盖了可变轴数时间计算、时序反例自动回写和中断后精确续查；当前150测试源码已通过公开`Planner.plan`和`Planner.export`的整批复测，重建相同的164条、572.004045秒指令摘要，四机及合并CSV共84,413条合并路径事件均完成结构与事件顺序检查。本版统一打包这些源码改进；工程师正在测试的EXE和0.1.12rc1基线保留。共同加工窗口的进一步修复仍在进行。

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
绕行形状库。本次新训练了时序预约网络，其它权重保持原版。源车型 CAD、RAPID、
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



