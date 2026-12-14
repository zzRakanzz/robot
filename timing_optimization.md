# 路线复用与多机器人节拍优化

## 开发版的关胶转场

对缩时后保留原空间路径的关胶转场，按运动段记录当前可选喷口，限于同一安装方式。保留进场前和转场结束时的喷口要求，每次改变标记都用新喷口在该段实际时长下检查速度。动态规划按切换次数、改动段数依次取最小值。开胶段不参与。缩时和换口得到的候选仍需重新核验实体净距与共同时间表。

以下为历史交付批次说明。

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

### 开发中的联合启动相位搜索

新开发代码的 `Planner.optimize` 已加入联合启动搜索。它读取完整时间表中的
开胶、关胶和执行结束事件，把机器人 i 的完整运动时长记为 B_i，启动等待记为 d_i。
目标时间为 Cmax = max_i(B_i + d_i)。加工重叠时长取各机器人实际开胶时间区间
交集的总长度，不用“机器人处于运动中”替代“正在涂胶”。

1. 以当前末机的各段涂胶区间为时间锚点，在允许的启动区间内同时考虑提前和延后。
2. 根据其他机器人的实际开胶起止时刻对齐区间边界或中心；以有限宽度保留多个组合。
3. 按预计末机时间优先、全机共同涂胶时间其次排序，同时保留不同启动相位。
4. 保留原连续胶路、喷口、轨道区间、轴位序列、运动时间和原关胶等待位置。
5. 将候选放回整批共同时间轴检查。发现干涉后，由原预约反馈求解关胶等待和先后关系，
   神经时序模块对反馈动作排序，重新检查通过的完整结果才参与替换。

单独生成候选的接口如下，返回的是时间建议；后续由 optimize 中的正常规划流程核验。

```python
from glueplan import propose_joint_phase_seeds
seeds = propose_joint_phase_seeds(
    selected_execution,
    minimum_overlap_s=1.0,
    maximum_seeds=6,
)
```

该模块按输入的机器人名册计算，未按四台机器人或某条胶路编号设置启动时间。
本轮几何核验及正式版本发布尚未完成；前表的已验批次仍为交付基准。

### 完整闭环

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
