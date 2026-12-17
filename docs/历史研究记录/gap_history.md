# 时序净距预测实验

此选项用于研究分支的时序排序实验。默认排程不加载该模型。它只决定是否提前探查相邻时差，禁止用预测概率放行机器人运动。

## 数据准备

训练集使用 UTF-8 JSON，顶层为 `records` 数组。每条记录来自同一干涉时刻、同一延时量的两个候选，分别延迟第一台和第二台机械臂。下例只展示格式。

```json
{
  "records": [
    {
      "pair": ["A","B"],
      "options": [
        {"history":[0.15,0.14,0.13,0.12,0.11,0.10,0.09,0.08],"clear":false},
        {"history":[0.08,0.09,0.10,0.11,0.12,0.13,0.14,0.15],"clear":true}
      ]
    }
  ]
}
```

- 每个候选提供按时间升序排列的 8 个机间最小距离，单位为米。采样时间从原干涉时刻前 0.65 秒到前 0.30 秒，间隔 0.05 秒。时间不足的样本跳过。不得将 50 mm 以上的距离统一写成 0.05。训练与推理都使用相同的距离模型。
- `clear` 根据候选在原干涉时刻的间距是否达到 0.007 米生成。两项均通过或均失败的样本也用于训练。该标签只描述一个时刻。
- 默认按无序机械臂对逐组留出。做多车型实验时，为所有记录填写 `station_group`，同一车型全部样本使用相同的组名。至少两组，且每折训练集都要有两类标签。不得以同车型不同文件名代替不同车型。
- 每次使用新的输出目录。训练需要 NumPy、SciPy 及当前版 glueplan 源码。

```powershell
python training/train_gap_history.py history.json study01
```

输出 `summary.json` 的 `held_out` 数组按序对应权重编号，从 0 开始。每折分别保存当前净距模型 `instant_序号.npy` 和历史模型 `history_序号.npy`。仅在留出组上评价该折。输出 `predictions.npz` 保留候选分数与标签。正确方向统计排除两项标签相同的记录，并列单列，不算正确。概率均方误差使用全部标签。

## 排程试验

```python
import numpy as np
from glueplan.gap_history import rank_shifts
from glueplan.fleet_launch import reserve_chains

weights = np.load("study01/history_0.npy", allow_pickle=False)
guide = rank_shifts(weights, measure)
result = reserve_chains(chains, pose, distance, shift_guide=guide)
```

上述代码在已有工站对象的仿真求解器内运行。`measure(a, qa, b, qb)` 使用两台机械臂及工具的实体几何，按机械臂编号与对应轴位姿计算完整距离，单位为米。`pose` 和 `distance` 沿用原机间核验接口。`chains` 包含当次生成的运动路径、喷口选择及待核验转场。保持 7 mm 阈值。最终判断读取 `joint_verified` 并检查请求的任务范围。

同时运行原时间预约、无条件相邻探查（`shift_guide=lambda *_: 1.0`）、仅当前净距和历史模型。逐项记录候选数、几何查询次数、规划耗时及末机完工时间。当前单车型组合实验中，时序模型减少候选数，同时引入更多查询，尚未缩短规划耗时。
