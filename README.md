# GluePlan SDK

## 工程师初步测试入口

初步测试固定使用本主分支的 **0.1.6rc1**。完整清单和最小调用见 [工程师交接说明](ENGINEER_HANDOFF.md)。

| 内容 | 下载或说明 |
|---|---|
| 可调用安装包 | [glueplan_sdk-0.1.6rc1-py3-none-any.whl](glueplan_sdk-0.1.6rc1-py3-none-any.whl) |
| 对应完整源码 | [glueplan_sdk-0.1.6rc1-source.zip](glueplan_sdk-0.1.6rc1-source.zip) |
| 工站输入和输出 | [input_output.md](input_output.md) |
| 文件摘要 | [SHA256SUMS-0.1.6rc1.txt](SHA256SUMS-0.1.6rc1.txt) |
| 实际测试结果 | [SDK_VALIDATION.json](SDK_VALIDATION.json)、[GitHub 拉取安装记录](GITHUB_VALIDATION.json) |

真实工站输入通过私有渠道另行交付，公共仓库不含现场 CAD、RAPID 和完整客户轨迹。算法输出供接收团队生成实机程序。主分支已移除 0.1.0—0.1.5 的十二个过时安装包和源码包，历史代码仍可从提交记录追溯。开发分支用于新算法联调，不与本正式测试版混装。

## 算法与调用

Python SDK，用于连续涂胶任务的可达性优先分配、路径生成与共同时间核验。
SDK提供独立算法入口，界面和录屏不是依赖项。当前EXE1.3.8使用0.1.5rc1，SDK按独立版本迭代。

当前算法候选版为 **0.1.6rc1**：`Planner.optimize`根据实际完工时间扩展缺失的执行臂候选，调用已训练的喷口与相对方向网络，联合关胶空程、任务分配和共同时间核验。保存已发生的搜索进度；更优完整方案通过核验后才替换时间表。52项安装包测试通过。方法见[执行候选扩展](execution_option_expansion.md)和[空程路径与核验反馈](air_path_feedback.md)，完整场景验收结果见`SDK_VALIDATION.json`。

项目仓库：https://github.com/zzRakanzz/robot

交付提供独立 wheel 和 `glueplan_sdk-0.1.6rc1-source.zip` 完整源码包。
下载 wheel 后可直接安装：

```bash
python -m pip install glueplan_sdk-0.1.6rc1-py3-none-any.whl
```

持续开发可拉取仓库后解压对应版本的源码；源码 ZIP 根目录直接含 `pyproject.toml`：

```powershell
git clone https://github.com/zzRakanzz/robot.git
cd robot
Expand-Archive -LiteralPath glueplan_sdk-0.1.6rc1-source.zip -DestinationPath sdk-source
cd sdk-source
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```

Linux/macOS 将 `Expand-Archive` 换为 `unzip ... -d sdk-source`。
每次迭代更新版本、源码包、wheel、摘要和变更说明；如仓库将来直接展开源码，
可在 `pyproject.toml` 所在目录直接 `pip install -e .`，无需再解压。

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

保留结果目录、输入清单与 SHA256。模型、坐标、轨域、原始胶路、TCP 和时间表
分别绑定，不能用旧车型的通过标志覆盖新输入。`process_policy.assess_reuse`
提供细分依赖检查，未改变的实体检查结果可以复用，TCP 或时序变化只失效其
依赖层。该策略接口提供恢复候选，不会用神经网络分数取代实际碰撞检查。

SDK 包含当前实际使用的已训练喷口/相对方向先验、接触动作排序权重和相对
绕行形状库。它们只对候选排序，未在本次打包中重新训练。源车型 CAD、RAPID、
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



