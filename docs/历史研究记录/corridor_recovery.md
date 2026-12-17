# 连续胶路受阻时如何改变接入位置

本地研究模块 `glueplan.corridor_recovery` 需要 NumPy。已安装的工程师测试版不含此模块。它负责生成候选，尚未接到 `Planner.plan` 的自动恢复分支。

## 入口与工艺方向

胶路的开胶方向由工艺指定。关胶进入时可以先抵达中间点或终点，再闭枪沿既有姿态序列回到起点。作业完成后沿末段退回接入点，返回已知通路。入口改变只影响空程，整段仍按原点序单次开胶。相邻胶路间可从已核验的关胶路径重新选取转场，避免逐条回到待机位。

1. `projected_trace` 接收 N×D 轴位初值、N×3 喷射目标、D×2 轴限、正运动学及雅可比矩阵回调和 D 个轴权重。雅可比矩阵用 N×D×3 排列。目标与距离用米，转动轴用弧度。回调内应使用当前喷口方向与登记喷距。输出轴位和每个目标的实际剩余误差。必须检查误差，发生限位时可能无法收敛。
2. `approach_options` 在起点、终点和中间位置分别搜索。每个接入点独立保留若干不同的入口姿态。对两段之间的两个控制姿态做联合扰动，保留代价较小且相互分散的路径。每次输出起始路径编号、接入点编号和四个控制姿态。设置 `knots` 可优先测试净距不足处附近的节点。
3. `splice_cycle` 拼接关胶进场、原向加工和关胶退出。接缝处必须是相同轴位。若加工端点无法与桥接段精确相接，应重新求解连接。返回的 `joint_verified` 和 `accepted` 均为假。

## 工站适配

同一轮搜索仅使用同一机械臂、同一物理装夹、同一工站版本下的进场路径。将登记的外轴区间直接写入对应轴限。同侧前后机械臂的区间分开设置。若更换车身、站位、导轨或喷口，须按新几何重建距离查询和路径依据。换轴数时要同步更换运动学、轴限和各轴尺度。

`score(paths)` 的输入为 B×K×D 数组，返回 B 个代价，越小越好。K 为 2 或 4。可用沿路径的最窄净距、接近车身的持续范围、关节间隙与转场时间组成代价。近似距离仅用于排序。以下代码中的 `prefixes` 是从当前待机位到各候选接入姿态的已知关胶路径，`trace` 为本次沿胶轨迹。

```python
from glueplan.corridor_recovery import approach_options, splice_cycle

def proposals(prefixes, trace, limits, score, motion_scale, separation):
    starts = [p[-1] for p in prefixes]
    for i, knot, link in approach_options(
        starts, trace, limits, score,
        scale=motion_scale, separation=separation,
    ):
        yield splice_cycle(prefixes[i], link, trace, knot)
```

将每个候选按当前轴速和工具速度重新计时，在所有指令节点及细分点检查完整几何、车身与自碰净距、跟踪误差。进入分配后还须对选中的转场以及全部机器人对重做共同时间检查。局部失败只淘汰对应的路径与姿态组合。没有找到方案时记录已尝试的喷口、接入点、受阻部件及搜索预算。

## 本地验证

对于跨侧加工，应从车身全部相关表面采样，避免遗漏远离目标胶条、但可能与连杆干涉的部件。调用 `measure, pitch = surface_distance_proxy(points_m, pitch_m=.014, cell_budget=5200000, cap_m=.30)` 建立近似距离查询，输入为 N×3 的表面坐标。有限的 `cap_m` 将查询范围向外扩展并限制最大返回距离，范围外直接返回上限。取正无穷时，范围外查询使用表面点最近邻。单元总数预算控制分辨率，返回的 pitch 是实际间距。调用 `measure(link_points_m)` 得到各采样点的距离估计。需要安装 geometry 依赖中的 SciPy。近似距离只用于搜索排序，验收仍依据原 CAD。

## 将恢复路线纳入新分配

本地源码版在空结果目录中可复用同一工站的历史搜索及本机生成的恢复记录。指定已解胶路的集合 `task_ids`，调用顺序如下。

```python
with Planner(station, results_dir=new_results) as planner:
    planner.catalog()
    summary = planner.reuse_searches(
        [(previous_results, previous_run_id)],
        recovered_pools=[recovery_pool_path],
    )
    assignment = planner.allocate(task_ids)
    result = planner.plan(assignment)
```

`recovery_pool_path` 指向可信的本地 `recovery_pool.json`，需保留其引用的单机核验记录及逐姿态观测。读取时核对场景、机器人、喷口、七轴位置、三种车身位置下的净距、采样间隔和来源摘要。恢复路线在任务分配前参与候选选择。历史分配、等待时间和机间核验结论均不继承。仅当本轮 `accepted` 和 `joint_verified` 均为真时，才将本批任务计为共同时间表通过。整车覆盖数还要核对原工站的全部任务编号。

恢复候选由独立的研究程序求解。当前 `plan` 不会自动触发该搜索，工程师手中的 0.1.12rc1 也没有该参数。

## 测试范围

在 SDK 源码目录运行 `python -m unittest discover -s tests -p test_corridor_recovery.py -v`。单元测试覆盖反向外轴、有限行程、不同维数、绕过中间障碍、任意接入点和断开路径拒绝。

Hercules 的三条困难胶路沿用独立求解得到的沿胶姿态，在相同的搜索参数下重新生成桥接段。三条均找到了通过静态抽样的连接。这个试验复用了当前车型的沿胶候选。四机时间表采用先前完整核验的三条路线，未用新搜索的局部结果替代其证据。
