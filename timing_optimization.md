# 路线复用与多机器人节拍优化

当前交付版本为SDK 0.1.12rc1和EXE 1.3.9；本说明以2026年12月11日的选用批次为准。

| 方案 | 覆盖 | 末机时间/s | 导轨累计/m | 四机同时涂胶/s |
|---|---:|---:|---:|---:|
| 当前选用批次 | 164 | 782.918124 | 112.997219 | 1.783387 |
| 新分配比较候选，未作为默认演示 | 164 | 781.888386 | 113.879522 | 0 |

选用批次clock_sha256为48468089774786aa1cbb14c6eb79616df9940538a2bab3ac529906aa567fa6f9。
它已在当前后端完成共同时间及静态检查，并新生成详细事件。最小机间净距下界
7.000115毫米，395652项机对采样检查；复用观测和新几何查询分开记录。
Windows安装包实际运行catalog、allocate、plan，覆盖164条、782.918124秒。
暖启动计算耗时76.51秒，不能作为新车型冷启动耗时。

上述是计划时间，未完成现场控制器和真实IO验收。当前四机共同涂胶时间仍短；
不能把四机器人都有任务描述为四台全程同时加工。选择较慢但保留共同加工的
批次不代表另一候选无效；两套比较的指令和结果分别保存。

## 调用

```python
from glueplan import import_station, Planner
station = import_station('station.zip', extract_to='workcells/car_A')
with Planner(station, results_dir='results/car_A') as planner:
    assignment = planner.allocate(progress=print)
    result = planner.plan(assignment, progress=print)
    if result.get('accepted') and result.get('joint_verified'):
        result = planner.optimize(result, progress=print)
        planner.export(result, destination='exports/car_A/optimized')
```

没有完整路线时，继续plan/verify并保留原结果目录。optimize可能提出尚未完成
的新候选；导出前检查返回的accepted/joint_verified，保留原可行解。

## 方法

1. 整段沿胶及进退场可行模式进入分配候选；导轨区间及初态固定取输入，不按任务平移。
2. 选择影响末机完工及导轨折返的关胶连接，以已验图、受净距限制的局部恢复和定向捷径改进。
3. 新空程先检查原车体、自碰和工具，再放回共同时间检查全部机器人组合。
4. 时序搜索利用完工余量调整启动、原关胶节点等待及加工配对。网络排序风险，不代替几何验收。
5. 输入改变只失效受影响层；新时序必须获得对应当前指令的检查结果，不能继承历史时间通过标志。

同工站、同任务集合的合格批次可提供启动延迟和关胶等待初值。完整有向空程、
喷口和节点时间相同，等待可以对应；空程改变时，只向同一空程段内唯一相同
轴位及喷口节点投影，匹配缺失或歧义则丢弃。

从已验执行构建空程图时，显式WAIT_START—WAIT_END区间不计作运动时间。
没有标记的驻留保留原用时；实际运动轴位与持续时间不变。此机制避免历史
等待重复进入转场代价。投影均标记inherited_acceptance=false。

```python
from glueplan import project_timing_seed
seed = project_timing_seed(previous_execution, new_execution,
                           match_wait_anchors=True)
assert not seed['joint_verified']
```

安装、初态、导轨及运动限制必须匹配。车型或几何变化后从当前输入生成候选。
另一车型泛化、实机动态约束和更长四机共同加工区间仍需进一步实验。
