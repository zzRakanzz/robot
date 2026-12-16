# GluePlan SDK 0.1.13.dev45

本开发分支用于多机器人连续涂胶工站的离线求解和联调。新增 `Planner.retime_fleet`，可在已核验的胶路上重新安排关胶等待，独立输出各臂七轴时间表、喷口、开关胶事件和等待区间。新工站以登记的机器人、曲线、实体和导轨区间为输入。

[下载 wheel](glueplan_sdk-0.1.13.dev45-py3-none-any.whl) · [源码、训练与示例](glueplan_sdk-0.1.13.dev45-source.zip) · [工程师指南](ENGINEER_HANDOFF.md) · [接口索引](SDK_REFERENCE_INDEX.md) · [摘要文件](SHA256SUMS-0.1.13.dev45.txt)

## 独立求解与固定路径调时

| 使用目的 | 版本或入口 | 读取的运动数据 |
|---|---|---|
| 复现本页独立整车实验 | dev45 wheel 和同版 examples | 登记工站与已训练参数，空结果目录 |
| 测试已有路线的调时 | `Planner.retime_fleet` | 同一工站完整的 SDK 导出 |
| 研究通行路径迁移 | [dev47 源码补丁](research/dev47-corridor-transfer.patch) | 本次求解产生的关胶运动，短行程整车实验进行中 |

### 3.2 m 行程，从工站解包到完整导出

四台机械臂在同一闭门车身上各自使用 3.2 m 行程。安装本页 dev45 wheel 后，以空结果目录启动，未读入历史路线。主循环在 321 次调用后接通 159 条，联合恢复再接入 5 条。最终 164 条全部通过共同时间表的离散复核，写出 22 个结果文件。含导出的计算用时约 5 小时 1 分 13 秒。

| 完整胶路 | 末机回位 / s | 四机同时开胶 / s | 六对机械臂合计检查次数 | 最小机间采样净距 / mm |
|---:|---:|---:|---:|---:|
| 164 | 291.257 | 2.751 | 376,169 | 14.69 |

[独立求解记录](REAL_STATION_VALIDATION.json) 的 `independent_cold` 给出输入条件和实测统计。时序网络在联合排程中计算了 2,986 次。该次输出的 `human_turn_forwards` 为 0，关于人工调姿模型的作用须查阅专门的对照试验。数据来自单一车型仿真，计算用时和仿真加工周期分别报告。

### 在既有路线中调整等待

同一款闭门车身的 164 条胶路由四台机械臂加工。以 dev40 从空结果目录独立求出的空间路线为输入，使用本版重新导出及调整既有等待。工程师初测基准仍为 dev40。

| 仿真条件 | 完整胶路 | 末机回位 / s | 四机同时开胶 / s | 最小机间采样净距 / mm |
|---|---:|---:|---:|---:|
| 原时间表 | 164 | 218.472 | 3.621 | 16.83 |
| 联合调时，网络排序 | 164 | 217.022 | 5.799 | 19.32 |
| 联合调时，数值排序 | 164 | 217.022 | 5.799 | 19.32 |

两组使用同一原时间表，每阶段最多尝试 48 个候选。网络给出 26 次预测，改变 1 次首选。两组均检查 15 个候选，接受的指令与时间一致。调时保持机器人归属、喷口、任务顺序、七轴位置序列及非等待段时长。调整后六个机对合计检查 288,084 次。采样结果用于仿真研究，实机与第二车型待测。

## 快速开始

在独立 Python 3.12 环境中下载以上两个文件。将源码 ZIP 展开至空文件夹，并把 wheel 放在同一目录。在含 `examples` 的目录执行以下命令。运行时依赖 NumPy、SciPy、python-fcl、OR-Tools 和可选的 PyArrow，训练工具单独安装。

```powershell
python -m pip install "glueplan_sdk-0.1.13.dev45-py3-none-any.whl[geometry,solver,export]"
python -c "import glueplan; print(glueplan.__version__, glueplan.__file__)"
python examples/solve_station.py station.zip work/results --fleet --extract-to work/input --online-connection-rank --continue-on-plateau --plane-y 0 --export work/output
```

示例车身中面为 Y = 0 m。换车时将 `--plane-y` 改为登记的中面坐标，单位为米。输入是已登记的工站包。首次求解应使用全新结果目录，禁止将其他车身或旧方案的路线复制进去。中途停止且已有检查点时，改用解包目录作输入，保留原求解设置与结果目录，详见[续算示例](ENGINEER_HANDOFF.md#中断后续算)。请根据现场工站登记车辆中面，详细说明见[研究版交接](research_handoff.md)。完整批次导出后，按需在同一工站重新分配等待。

```powershell
python examples/retime_verified.py work/input work/output work/paired --results work/review --max-trials 48
```

成功后打开 `work/paired/fleet.json`，核对 `retiming.changed`、`execution_metrics` 和 `report`。若已有时间表未改善，原计划会保留。更换场景、导轨或参数需重新求解。空目录运行包含整车求解，已有时间表调时只验证固定路径下的时间变化。

## 交付范围

- [安装测试](PACKAGE_VALIDATION.json)记录 1,410 项运行测试和 43 项训练测试。测试在 Windows 本地执行。
- [联调对比](CURRENT_BENCHMARK.json)记录三个时间表的共同开胶、末机回位和距离统计。
- [变更记录](CHANGELOG.md)包含本分支版本沿革。原开发版本可从提交历史提取。
- 提供 SDK 源码、算法权重、训练代码、示例、测试及说明。实际工站、CAD、现场程序与完整路径由数据提供方单独交接。控制程序和实机认证不在本包内。
