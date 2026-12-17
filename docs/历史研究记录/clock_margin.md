# 按全体机器人速度余量调整共同时间轴

本地研究接口为 `glueplan.clock_margin.propose_time_map`，需要安装 geometry 依赖。该函数供已经取得共同时间表的研究人员调用。输入必须包括完整的七轴等运动数据，仅凭胶路编号或任务时间表无法计算。函数不改变工站注册、可达性筛选、胶路归属及次序，也不自动重写已有结果。

## 输入

| 参数 | 数据与单位 |
|---|---|
| clock | 共同时间表，含 rows、original_events、Cmax_s、clock_sha256 和 command_clock_sha256。每个采样时刻均含全部机器人状态。 |
| load_arm(robot_id, tool_symbol) | 返回登记的运动学模型，需要基座变换、导轨方向、各转轴和轴心、末端安装变换、喷口及外延定义。 |
| limits | 各机器人分别声明 axis_speeds（首项为导轨 m/s，其后为各关节 rad/s）、air_m_s 与 dispense_m_s。 |
| rate | 相对于原时间的区间缩短比例变化上限，默认 2/s。该参数不表示机器人关节加速度。 |
| gain | 允许的最大局部倍速，默认 1.5，仍受每个轴和喷口速度限制。 |
| switch_guard | 在喷口选择事件前后保留的禁止提速时段，默认各 0.05 s。 |

## 调用

```python
from glueplan.clock_margin import propose_time_map

proposal = propose_time_map(
    execution["common_clock"], geometry.load_arm, limits
)
print(proposal["proposed_Cmax_s"], proposal["speed_audit"]["arms"])
```

返回的 source_times_s 和 mapped_times_s 逐项对应。对每一个机器人，前后两个原始时刻之间的共同运动进度采用相同映射。开胶区间的持续时间锁定，任何机械臂需要放慢且与锁定段冲突时停止本次调时。工具切换时按前一个采样点所选喷口计算到下一点的速度。已有超速区间允许延长。

## 接入与复核

在引擎中用 `sdk_joint_air_clock.encode_joint_air_time_map(components, execution, proposal)` 生成变更后的空程节点、起始延迟和等待时长。再将返回的 components、start_delays_s 和 air_node_waits_s 交给原有的 compose_execution。保持全部原始加工点和同一时间的事件顺序。新时间表只是一项候选，必须绑定到当前场景，重新检查轨迹速度、工件与机器人间的净距及全部机对时序。通过前不得替换已验记录。

连续缩短比例通过前向、反向两次扫描求得，计算量随公共时间节点数线性增长。速度估计先按刚体运动的弦长和二阶导数上界筛查，接近限制时细分并计算喷口速度。浮点数极接近的时间节点保留顺序，核验报告单列小于 100 ns 的区间数和最大时长容差。该接口用于仿真研究，不生成控制器程序。机器人加速度、冲击及控制器实际插补需另作验证。

常规 `Planner.optimize` 的默认行为保持不变。改变机械臂数量、导轨区间、基座、车型或胶路时，先重新生成与工站绑定的轨迹再调用该接口。

