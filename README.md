# GluePlan SDK 0.1.13.dev17

[安装包](glueplan_sdk-0.1.13.dev17-py3-none-any.whl) · [源码、训练与示例](glueplan_sdk-0.1.13.dev17-source.zip) · [校验值](SHA256SUMS-0.1.13.dev17.txt) · [工程师交接](ENGINEER_HANDOFF.md)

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


## 从空结果目录计算完整工站

本版本冻结了整车求解实验使用的 Python 模块、网络参数和命令行入口。工站数据由使用方提供。准备 Python 3.11 环境，在源码根目录执行以下命令。请使用全新的结果、解压及导出目录。

```powershell
python -m pip install "./glueplan_sdk-0.1.13.dev17-py3-none-any.whl[geometry,solver,export]"
python examples/solve_station.py station.zip results/full --extract-to inputs/full --fleet --continue-on-plateau --calls 550 --plane-y 0 --entry-budget 12000 --export exports/full
```

输入为已登记的工站包。车身中面参数按工站坐标填写，示例中为 0 m。传入新车型时请核对轨道范围、初始位姿、工具定义和胶路方向。该命令允许求解器在本次运行内利用新找到的轨迹，未加载历史结果。全量实验不传 --tasks。仅在原进程结束后增加 --resume 续算，中断续算与首次启动分开登记。

从最后一条 fleet_result 消息读取 requested、verified、joint_verified、all_active_complete 和 export_directory。connected 表示初始分配连通数。恢复阶段还可能增加可执行胶路。导入成功、生成检查点、全量联合核验通过和完成导出分别记录。输出用于离线仿真及工程接口联调。

[输入和输出定义](input_output.md) · [研究方法及接口](ENGINEER_HANDOFF.md)



## 复现和接入

解压同版源码包并将 wheel 放在源码根目录。工站压缩包由项目方提供，解包目录只放输入，结果目录存放本次搜索产生的检查点，导出目录在全量通过后写入。首次运行请保留日志和版本摘要。新车型需要独立登记坐标、车身、轨道、初始关节、喷口和工艺曲线。

工程软件应按行解析标准输出 JSON。计算期间持续读取进度，等待最终 fleet_result。逐条检查 scheduled_assignments 中的机器人、顺序、胶路、喷口和开关胶时间。execution_metrics 中的 makespan_s 为末机完工时刻，simultaneous_all_s 为全部机器人共同开胶秒数。任务总量以工站为准。

[安装核对](PACKAGE_VALIDATION.json) · [仿真复核](REAL_STATION_VALIDATION.json) · [变更记录](CHANGELOG.md) · [时序网络](neural_common_clock.md)
