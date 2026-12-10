# 路线证据复用与多机器人节拍优化

## 调用

```python
from glueplan import import_station, Planner
station = import_station("station.zip", extract_to="workcells/car_A")
with Planner(station, results_dir="results/car_A") as planner:
    assignment = planner.allocate()
    result = planner.plan(assignment, progress=print)
    if result.get("accepted") and result.get("joint_verified"):
        result = planner.optimize(result, progress=print)
        result = planner.verify(result, progress=print)
        planner.export(result, destination="exports/car_A/optimized")
```

没有完整路线时继续verify并保留相同results目录。可选timing_reference输入是算法
导出的完整执行对象；它提供时间建议，几何通过状态由本次计算产生。

## 当前算法

1. 可达的整段胶路及进退场连接先进入分配候选，独立导轨范围和断口来自工站输入。
2. 按机器人实际完成时刻及导轨折返选择瓶颈空行程。连接失败后，以实际干涉位置
   分解连接；按各轴输入范围归一化搜索，保持沿胶轨迹和等待的物理位置。
3. 每条新空程检查原车身、工具和机器人实体。把它放回整批时间表，核验所有
   机器人组合；只有完整节拍或同节拍并行性改进才替换已验结果。
4. 时序优化利用较早完工机械臂的余量，在实际加工区间上提出配对。原关胶节点
   可用于等待；加工不中途逐点停顿。已知几何观测复用，未完成搜索保存进度。
5. 启动时间、等待时间和空间路线的修改均更新本次结果，导出引用对应指令摘要。
   喷口、车型、机器人数量和导轨区间变化后，重新计算受影响部分。

## 当前结果（2026年12月11日）

SDK0.1.5rc1默认公开接口在164条实际胶路上完成optimize、verify和export：

| 结果 | 末机时间/s | 导轨累计移动/m | 四台同时开胶/s |
|---|---:|---:|---:|
| 优化前完整方案 | 808.900094 | 123.7075 | 1.783387 |
| 当前SDK默认优化及EXE1.3.8 | 788.780540 | 114.602180 | 1.783387 |
| 独立空程优化最佳研究方案 | 782.918124 | 112.997219 | 1.783387 |

默认方案398946项机对检查全部通过，最小机间净距下界7.000418毫米；原始几何
未改变。独立最佳方案395652项检查通过，它与默认方案的时序和导出分别保存。
详细摘要见CURRENT_BENCHMARK.json。不能把不同计划的净距或事件混用。

EXE1.3.8已安装相同后端与默认时间表。单文件异目录启动、正常分配164条、
四台在393.20秒同时沿胶开胶、末帧164/164关胶、拖动、相机及复位已实际检查。
独立目录正常分配35.87秒，利用的是当前输入匹配的已验路线；新车型的冷启动
计算时间需要另测。SDK0.1.6rc1有52项安装包测试；完整场景的公开接口测试见SDK_VALIDATION.json。

## 并行优化的剩余问题

扩大启动相位自由度可提出更长共同加工窗口，但目前新候选在连杆与喷嘴之间
发生真实干涉。继续使用原节点等待、提前穿越再等待的修复仍未产生可采用的
更优整批方案。因此四台同时开胶累计仍为1.783387秒，当前交付保持已验时间表。
下一轮需要把该冲突继续反馈到转场空间路线和任务配对。

当前已有喷口/相对方向网络及接触动作排序网络，随包保留训练权重；本轮未重训。
当前实际CAD实验采用ABB IRB4400＋E1与喷口前50毫米虚拟末端。通用候选接口支持
不同机器人数量和轴数，其他实体机器人由相应模型适配器计算，其他车型实验待提供数据。

源码ZIP与wheel按版本保留发布时内容；最新桌面集成和实验状态以本仓库的
CURRENT_BENCHMARK.json、EXE_VALIDATION.json和本说明为准。


## SDK0.1.6rc1

本轮公开接口完成164条任务的optimize、verify、export。末机时间787.735545秒，
导轨累计移动114.523195米，四台同时加工1.783387秒。
增加实际节拍驱动的执行候选扩展，并在普通optimize请求中调用已训练网络。
新候选的完整进退场尚需继续推进，本轮没有据此宣称新的任务归属收益。
方法和计算记录见execution_option_expansion.md、GEOMETRY_CACHE_BENCHMARK.json。
EXE1.3.8仍使用0.1.5rc1，本次优先交付独立SDK。
