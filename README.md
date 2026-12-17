# GluePlan SDK 0.1.13.dev58

面向已注册 ABB 涂胶工站的离线开发版。可从工站 ZIP 独立计算执行臂分配、进退场、连续点胶、关胶转场和多机时间表。机器人数量由工站登记决定。已试验同一 Hercules 车身的两种直线导轨行程。尚待第二车型及现场控制器实验。

[下载 Windows x64 安装包](packages/glueplan_sdk-0.1.13.dev58-py3-none-win_amd64.whl) · [校验值](packages/SHA256SUMS.txt) · [调用示例](examples/run_station.py) · [工程交接](ENGINEER_HANDOFF.md) · [算法与实验](research/README.md)

## 安装与调用

建议使用 Windows x64 的 64 位 CPython 3.12。在有仓库读取权限的电脑上运行以下 PowerShell 命令。若仅收到交付 ZIP，可直接安装其中的 wheel，并运行同目录的 run_station.py。

~~~powershell
git clone --branch codex/neural-common-clock --single-branch https://github.com/zzRakanzz/robot.git
Set-Location robot
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install .\packages\glueplan_sdk-0.1.13.dev58-py3-none-win_amd64.whl
& $python -m pip check
& $python .\examples\run_station.py D:\inputs\station.zip D:\jobs\cold01 --cold
~~~

安装依赖需要连通软件源或准备离线依赖目录。工站输入、车辆模型、现场程序和生产数据不随源码发布。工站 ZIP 使用已注册的 glueplan_station/v1 格式，具体内容见工程交接。

~~~python
from pathlib import Path
import glueplan

station = Path(r"D:\inputs\station.zip")
root = Path(r"D:\jobs")
first = glueplan.train_station(station, root / "train01", passes=2)
second = glueplan.train_station(station, root / "train02", passes=2)
for result in (first, second):
    print(result["training"]["previous"], result["training"]["revision"])
    print(result["scheduled"], result["active"], result["pending"])
    if result["joint_verified"]:
        print(result["report"]["makespan_s"])
~~~

两次调用各自建立新任务目录。第一轮采集样本并更新三个网络，第二轮按同一工站标识加载参数，重新搜索路径。模型在获得相应训练样本后更新。没有进入协同排程的工站可能没有时序训练样本。求解结束后进程退出。

## 入口和权重

|调用|用途|
|---|---|
|glueplan.import_station(source, extract_to=folder)|只导入、解析和浏览。导入成功不代表轨迹通过核验|
|glueplan.train_station(source, folder, passes=2)|导入、自动训练、求解、联合复核、导出。默认模型目录为 folder.parent / station_models / 工站标识|
|cold=True|新目录独立求解，不读历史路线和共享工站权重。保留随软件发布的通用先验|
|model_dir=path|在指定模型目录按工站标识保存参数。每个标识同时只用一个写入进程|
|prior=path|显式指定某次 weights.npz，更新结果留在新任务目录|
|resume=True|仅恢复中断的同一任务。保持输入、参数及原目录一致，读取 checkpoint.json|

cold、model_dir 和 prior 三者互斥。每个工站使用可长期保存的结果目录，勿把共享权重仅保存在临时解压目录。Python 接口同步等待子进程结束，宿主程序应在后台工作线程或独立进程调用。

## 判读结果

单臂阶段读取 progress.json。static_pass 按执行臂列出已形成往返的任务，pending 列出尚待搜索的任务。最终以 summary.json 为准。完整协同覆盖需要 joint_verified 为真、scheduled 等于 active 且 pending 为空。另查 deferred 是否有未进入本次活动集的胶路。独立运行的整车周期取 report.makespan_s，四臂累计运动时间是不同指标。

clock.json 为通过联合检查的七轴指令，events.csv 记录状态转换。详情见 [文件与字段](ENGINEER_HANDOFF.md)。开发版输出为仿真结果，controller_certified 为 false。

## 从源码构建

源码已包含核心求解器、训练与轨迹恢复实现。构建仅需当前检出的文件。请使用 Windows x64、Python 3.12、Zig 0.13，并确保 zig 命令可用。

~~~powershell
& $python -m pip install "setuptools>=68" build wheel
& $python .\research\build_training.py
& $python -m pip install --force-reinstall --no-deps .\dist\glueplan_sdk-0.1.13.dev58-py3-none-win_amd64.whl
& $python .\research\run_tests.py
~~~

- [工站训练 API](src/glueplan/training_api.py) 负责启动隔离的求解进程。
- [工站与路线计算](src/glueplan/_training/cold_station.py) 组织输入、恢复、转场、核验与导出。
- [网络与权重](src/glueplan/_training/station_learning.py) 负责分配、连接与交会预测。
- [喷嘴姿态与撤出](src/glueplan/_training/end_recovery.py) 处理受阻胶路。
- [协同排程](src/glueplan/_training/simultaneous.py) 调整等待和闭合行程次序。
- [历史资料](docs/历史研究记录) 保留早期版本的独立实验与交接记录。请按记录中的版本解读。
