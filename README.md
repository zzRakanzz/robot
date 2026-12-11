# GluePlan SDK：协同时间表开发分支

当前开发版本为 **0.1.9.dev1**。本轮修复新任务次序首次核验时无法进入预约反馈的问题：已有实际冲突和目标加工组的候选，不再需要先取得同次序的完整已验时间表。任务、机械臂数量、导轨和几何来自工站输入。

77项独立安装测试通过。安装后的普通核验阶段已使用真实164条输入运行，并实际进入不带同次序已验时间表的反馈分支。本轮返回待求解，没有把新候选标为通过，也未重新测试完整的公开API调用链。当前正式已验方案仍为164条、787.735545秒、四机共同加工1.783387秒。详情见 `SDK_DEVELOPMENT_019.json`；main和EXE尚未替换。

## 安装与源码

```powershell
python -m pip install .\glueplan_sdk-0.1.9.dev1-py3-none-any.whl
Expand-Archive -LiteralPath .\glueplan_sdk-0.1.9.dev1-source.zip -DestinationPath .\sdk-source
cd .\sdk-source
python -m unittest discover -s tests -v
```

源码包根目录包含pyproject.toml、全部算法代码、既有训练权重、测试和接口文档。实际工站计算需额外安装几何与导出依赖，见源码 `docs/input_output.md`。工站CAD和原始RAPID由调用方提供，不包含在公共仓库中。

## 调用

```python
from glueplan import import_station, Planner

station = import_station("station.zip", extract_to="workcells/car_A")
with Planner(station, results_dir="results/car_A") as planner:
    allocation = planner.allocate()
    result = planner.plan(allocation, progress=print)
    if result.get("accepted") and result.get("joint_verified"):
        result = planner.optimize(result, progress=print)
        result = planner.verify(result, progress=print)
        planner.export(result, destination="exports/car_A")
```

首次核验和已有方案的优化共用加工窗口、关胶等待和完整共同时间检查。有同次序已验方案时，优化未完成会保留它；首次求解未完成则返回无已选时间表的待求解状态。算法不会因为用了旧车型的结果，给新车型继承通过标志。

新行为及采样范围见 [到达窗口与首次核验反馈](reserved_arrival_feedback.md)。使用同一结果目录可继续计算。任务环移和空间让行通道正在独立实验中检查，尚不作为本版已接入的正式分配算子宣传；本轮未重训神经网络。

输出保留任务顺序、机械臂完整时间表、外轴与关节位置、TCP、喷口、空行程、加工、等待和开关胶事件。实机控制程序由接收团队生成。
