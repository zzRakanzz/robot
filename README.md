# GluePlan SDK：协同时间表开发分支

当前开发版本为 **0.1.8.dev1**。本轮将完整加工段的到达窗口检查、实际关胶节点上的分散等待搜索，接入普通优化流程的预约反馈调度。胶路和加工方向保持原定义；机器人数量、导轨范围和场景从输入读取。

72项独立安装测试通过。安装后的调度核心已在真实164条胶路上执行新策略，保留已验的787.735545秒时间表、1.783387秒四机共同加工时间。本轮没有取得更短的完整节拍。该版本未重新测试完整的公开API调用链，记录见 `SDK_DEVELOPMENT_018.json`；正式main与EXE仍保留原交付版本。

## 安装与源码

```powershell
python -m pip install .\glueplan_sdk-0.1.8.dev1-py3-none-any.whl
Expand-Archive -LiteralPath .\glueplan_sdk-0.1.8.dev1-source.zip -DestinationPath .\sdk-source
cd .\sdk-source
python -m unittest discover -s tests -v
```

源码包根目录包含pyproject.toml、全部算法代码、原有训练权重、测试与接口文档。真实工站计算需额外安装几何与导出依赖，见源码 `docs/input_output.md`。工站CAD和原始RAPID由调用方提供，不包含在公共仓库中。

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

新策略及采样范围见 [到达窗口与关胶时序反馈](reserved_arrival_feedback.md)。使用同一结果目录可继续计算；完成的观测绑定实际场景与父时间表，局部通过不会直接变成整批通过。

输出保留任务分配顺序、完整机械臂时间表、外轴与关节位置、TCP、喷口、空行程、加工、等待和开关胶事件。实机控制程序由接收团队生成。
