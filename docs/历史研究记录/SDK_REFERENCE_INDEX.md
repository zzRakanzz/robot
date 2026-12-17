# 当前 SDK 接口索引

| 操作 | Python 入口 | 输入与读数 |
|---|---|---|
| 登记数据准备 | examples/prepare_station_inputs.py | [工站资料与接口](input_output.md) |
| 导入与解包 | import_station | 已登记目录、station.json 或 ZIP |
| 检查清单 | Planner.catalog | 机器人、导轨、胶路、算法 |
| 分步试算 | Planner.allocate、Planner.plan | [首次探查与恢复](first_station_search.md) |
| 求解并共同核验 | Planner.solve_fleet | [完整调用及续算](research_handoff.md) |
| 导出 | Planner.export | 批次的实际任务归属、角度、外轴、末端和事件 |
| 固定路径重新调时 | Planner.retime_fleet | 原生结果目录至独立新目录，查看 retiming 与 execution_metrics |

[工程师交接](ENGINEER_HANDOFF.md) · [模型训练](training_geometry_policies.md) · [时序约束](neural_common_clock.md) · [开发](development.md) · [最近变更](CHANGELOG.md)
