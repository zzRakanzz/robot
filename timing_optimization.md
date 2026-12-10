# 路线证据复用与四机节拍优化

## 调用

```python
import json
from glueplan import Planner

with Planner("workcells/car_A", results_dir="results/car_A") as planner:
    assignment = planner.allocate()
    result = planner.plan(assignment)
    # 未完成时继续 planner.verify(result)，保留相同结果目录。
    if result.get("accepted") and result.get("joint_verified"):
        with open("previous_selected_execution.json", encoding="utf-8") as stream:
            previous = json.load(stream)
        improved = planner.optimize(result, timing_reference=previous, progress=print)
        planner.export(improved, destination="exports/car_A/optimized")
```

没有历史时间表时省略 `timing_reference`。引用文件是算法导出的完整执行对象，
包含 `native_request`、`common_clock`、`start_delays_s` 和 `air_node_waits_s`，
不是人工填写一组通过标志。长计算可通过原来的 progress 回调观察进度。

## 算法

1. 对照机器人、初态、基座、导轨和运动限值。历史与当前共享参数不同则拒绝时序投影。
2. 等待点按整条空行程的七轴位置、喷口、原节点时间匹配。改变、缺失或重复匹配的路线不继承旧等待。
3. 先保留当前完整可行计划。固定末机完工时间的上界，在较早完工机械臂的余量内生成新的开工时刻。
4. 对已有同时涂胶区间的同一区域机械臂，优先保持其相对时序；其他机械臂在实际加工区间上配对。该分组来自输入中的区域定义，与机器人名字无关。
5. 遇到真实几何冲突，在原有的关胶运动节点等待。阶段入口与对方阶段结束构成有限的让行候选，避免只在接触附近连续追加极短等待。
6. 静态路线不变时保留其已验结果；任何新时间表必须重新检查完整机器人名册的全部组合，才可替换原计划。默认按末机时间、同时加工和等待量选择结果。

`project_timing_seed`、`propose_slack_overlap_seeds` 是可单独调用的纯数据接口；
输出始终为候选，`accepted=false`、`joint_verified=false`。
实际接纳由独立工作进程中的原几何算法完成。机器人数量由输入决定；
当前真实几何适配器仍为 ABB IRB4400＋导轨。

## 当前实测

同一套 164 条完整路线，时序复用后由 1067.9501 秒降为 808.9001 秒，
减少 259.05 秒（24.26%）。新时间表有 72,269 个共同采样时刻、433,614 次
完整机对检查，最小机间净距下界为 49.37 mm；三机同时涂胶 1.2778 秒，
四机同时涂胶仍为 0。导轨累计行程 123.7075 m 尚未降低。
该结果属于当前 CAD 几何与 50 mm 虚拟末端的路线验证，不等于新正式 TCP
已经完成实机校准。正式 TCP 变更保留本体证据，单独复核末端跟踪与速度。

当前候选版同步提供上述算法源码；四机同时加工的后续候选与已验的节拍结果
分别记录，失败候选不会覆盖可行版本。

## 0.1.3rc1 的反馈修复

时间配对候选现在同时携带各机械臂的实际胶路、喷口、沿胶模式和局部开始时间。
同一候选由共同时间核验传到等待修复，不再丢失目标加工段。修复在原始关胶节点
提出等待，重新检查全部机对；当前真实案例中该调用链已执行，失败候选仍与
808.9001 秒的已验结果分开保存。当前剩余冲突为退出段与另一机械臂的转场段，
不能将数值上存在的四机加工重叠当作整批无碰撞结果。

使用独立数学依赖目录时，应把 NumPy、SciPy 与 FCL 三者的包目录全部传入
`dependency_paths`。调用方父进程能导入 NumPy，不代表隔离工作进程也能找到它。
标准虚拟环境中安装 `[geometry]` 则不需要额外传路径。
