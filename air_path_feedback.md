# 空程路径生成与核验反馈

`0.1.4rc1` 在已有整段路线和共同时间核验的基础上增加反例驱动空程优化。
输入是当前工站真实求得的关胶路径；没有按胶路编号指定姿态、喷口或导轨位置。
当前车身案例中的单臂结果与四机共同时间结果分别记录。

## 调用

```python
from glueplan import optimize_air_path, remap_air_wait_nodes

# path: q7（首项导轨位移，后续为转动轴）、time_s、tool_symbol。
# q7 是已有 ABB 数据的字段名，函数本身支持不同轴数。
# 米、弧度、秒；所有节点必须关胶。
candidate = optimize_air_path(
    path,
    duration_for=current_station_duration,
    verify_edge=current_station_body_self_checker,
    protected_indices=[int(i) for i in original_wait_nodes],
    maximum_new_edges=64,
    proposal_order="counterexample_rail",
)
new_wait_nodes = remap_air_wait_nodes(
    original_wait_nodes, candidate["path"]["source_node_indices"]
)
```

两个回调必须由实际工站提供：

| 回调 | 输入 | 输出 |
|---|---|---|
| `duration_for` | 起终点轴位姿、喷口 | 满足当前运动限制的连接时间（秒） |
| `verify_edge` | 起终点轴位姿、连接时间、喷口 | `valid` 及实际几何记录；失败时可返回 `failed_sample_index`、`required_samples` |

`verify_edge` 必须检查该连接的完整实体。轴位姿不是喷嘴 TCP；回调负责由当前
机器人模型计算喷嘴、连杆和车身关系，采用输入工站的导轨范围、工具与净距条件。
示例中的空函数名是应用提供的回调，不是内置的通过判定。

## 反例如何改变下一次路径搜索

1. 按导轨往返量和可节省时间评估连接，首先尝试原空程的首尾直连。
2. 实际几何失败时，读取失败位置。以各轴在该路径上的变化范围归一化，
   在原有安全路径中找到距失败位姿最近的保留姿态，将连接分成前后两段。
3. 将分段重新加入候选队列。完整通过的连接加入有向图；原相邻连接保留。
4. 在有向图上按时间、导轨总移动、保留节点数选择路径。加工轨迹、工艺点
   顺序、起终点以及明确保护的等待节点保持原定义。
5. 将新空程和原加工轨迹重新组成全部机器人的共同时间表，运行正常静态与
   全机对核验。单臂连接通过只产生候选，不继承四机通过标志。

`maximum_new_edges` 是本次候选预算。预算不足返回现有路线和已完成的记录，
不将未查询部分写为碰撞，也不据此判定任务不可达。

## 核验顺序

`verification_sample_indices(n, priority_fractions=...)` 先查询历史反例位置，
再检查端点并逐层二分区间。返回集合仍完整覆盖原登记的 `0..n` 均匀采样点。
明确失败可以提前退出；成功仍要求全部采样点完成。
ABB 原生静态检查和关胶连接反馈已调用同一实现。

当前 ABB 几何核验间隔为不超过 25 ms、导轨 4 mm、转动轴 0.01 rad 三者的
联合细分要求；车身横向 −1、0、+1 mm 下车身/自碰净距 1 mm，机间净距
7 mm。这里描述当前实验条件，通用回调不固定这些数值。当前是离散路径核验。

## 等待和工具状态

每个实际等待节点必须加入 `protected_indices`。`remap_air_wait_nodes` 将等待
映射到完全相同的保留姿态，拒绝把已删除姿态上的等待挪到其他地方。
不同喷口必须属于同一刚性工具。真实换装工具应独立分段，不能跨换装动作截短。
开胶路径不能交给该函数；它只优化进场、转场、退出等空程。

## 与现有 Planner 的关系

`Planner.plan/verify/optimize` 继续使用真实后端的生成与共同时间核验。
本版 `optimize_air_path` 是独立可调用的路径生成函数，应用将其结果送入正常的
全机对核验流程。`Planner.optimize` 默认节拍搜索尚不自动遍历所有空程调用它。
因此不能把单次独立空程优化结果解释为 EXE 已自动采用的新时间表。

本版没有重新训练神经网络。沿用原有喷口/方向网络与接触动作网络；本次新增的
路径分解由实际核验反例驱动。当前车型以外的迁移结果与真机试验另行记录。
