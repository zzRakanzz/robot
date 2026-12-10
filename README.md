# GluePlan SDK：协同时间表开发分支

本分支版本为 **0.1.7.dev3**，用于继续优化真实车身连续点胶的任务分配、完整进退场路线和多机器人时间表。当前交付版仍在 `main` 分支，EXE尚未安装本开发版本。

本轮将加工事件对齐、机械臂先后关系交换和加工区间保持接入普通 `Planner.optimize`；当前时间表与候选扩展、重分配交替获得计算机会。修复了干涉反馈后新分配错误进入“优化已有时间表”的调用问题。新增分配现在先进入实际规划和核验。

56项源码及安装包测试通过。安装后的公开优化、核验接口完成164条真实胶路复测，保留已验的787.735545秒时间表，四机共同加工1.783387秒。本轮完成调用链修复，更多四机并行和更短节拍仍在继续优化。实际测试记录见 `SDK_DEVELOPMENT_017.json`。

## 安装与源码

```powershell
python -m pip install .\glueplan_sdk-0.1.7.dev3-py3-none-any.whl
Expand-Archive -LiteralPath .\glueplan_sdk-0.1.7.dev3-source.zip -DestinationPath .\sdk-source
cd .\sdk-source
python -m unittest discover -s tests -v
```

源码根目录包含 `pyproject.toml`、算法代码、训练权重、测试、接口说明和变更记录。实际几何计算需要安装几何依赖，Parquet导出需要PyArrow，详见 `input_output.md`、`development.md` 和源码中的 `docs`。工站CAD和完整实测轨迹由使用者输入，不包含在公共仓库中。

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

持续求解使用同一个结果目录。已通过的完整方案保留；失败的时序、等待和转场候选继续反馈至规划，不覆盖已验方案。胶路编号、机器人数量、导轨区域和范围来自输入。机器人运动学和几何仍由对应模型适配器计算。

输出保留四机时间表、各轴位置、TCP、喷口选择、空行程、加工、等待和开关胶事件。实机程序由接收团队生成，本SDK不承担控制器程序转换。
