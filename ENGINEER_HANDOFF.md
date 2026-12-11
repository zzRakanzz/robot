# 工程师初步测试交付清单

当前初步测试使用主分支的 **GluePlan SDK 0.1.12rc1**。下载同一版本的安装包、源码和说明。开发分支中的候选算法单独联调，不混用版本文件。

仓库：https://github.com/zzRakanzz/robot

## 需要交付的文件

| 文件 | 用途 | 是否必需 |
|---|---|---|
| `glueplan_sdk-0.1.12rc1-py3-none-any.whl` | Python 可调用算法安装包，包含已有学习权重 | 是 |
| `README.md` | 安装、调用和版本入口 | 是 |
| `input_output.md` | 工站数据格式、坐标和输出定义 | 是 |
| `ENGINEER_HANDOFF.md` | 本清单、初测步骤和交接边界 | 是 |
| `SHA256SUMS-0.1.12rc1.txt` | 安装包与源码的 SHA256 摘要 | 是 |
| `glueplan_sdk-0.1.12rc1-source.zip` | 算法代码、测试、示例和详细文档；安装后调用无需解压源码 | 二次开发需要 |
| `SDK_VALIDATION.json`、`GITHUB_VALIDATION.json` | 实际运行和仓库拉取测试记录 | 建议 |
| `THIRD_PARTY_NOTICES.md` | 第三方算法及依赖说明 | 建议 |

公共仓库没有现场 CAD、原始 RAPID、完整客户轨迹或控制器程序。要复现真实车身加工，还需要通过双方约定的私有渠道交付规范化工站输入包。仅下载 wheel 可以检查导入和合成例子，不能据此复现 164 条真实胶路。

## 工站输入需要包含什么

入口为根目录含 `station.json` 的规范化 ZIP，或已解压的规范化工站目录。清单采用 `glueplan_station/v1`，包含工站身份、后端、相对数据根目录和米／弧度／秒单位；完整字段与目录示例见 `input_output.md`。私有完整范本同时含桌面入口station_manifest.json及SDK入口station.json，共用同一workspace；examples/prepare_station_inputs.py封装已经完成坐标、关节、工具和显示注册的数据。PVC参考模型可选。RAR 中的原始现场文件需要先转换为该格式，不能把任意数模压缩包直接当作可运行工站。

实际工站应提供机器人运动学和实体模型、车身 CAD、基座与工件坐标、导轨方向和区间、初始轴位、喷口与 TCP、完整胶路、开关胶边界及速度／距离约束。前后轨域分别声明，机械臂不跨越各自区间。本车型名义端点相接，未声称已测得正宽度物理断口；独立轨段身份及所有权保持。数模文件的单位和装配变换必须与清单一致。

已有合格路线和时间表可以作为该工站的可复用输入一并私有交付；变更车型、胶路或工具后，算法根据实际依赖决定复用范围。不能将旧车型的通过状态复制到新车型。

## 环境和安装

使用 Python 3.11 或更新版本。实际原生几何环境已经在现有 Linux 环境运行；Windows 需要可用的 `python-fcl` 及其原生依赖。wheel 为纯 Python 包，并不包含 FCL、机器人控制器或仿真软件。

```bash
python -m pip install ./glueplan_sdk-0.1.12rc1-py3-none-any.whl
python -m pip install numpy scipy python-fcl ortools pyarrow
python -c "import glueplan; print(glueplan.__version__)"
```

若已有完整几何环境，可通过 `Planner(..., python_executable=..., dependency_paths=[...])` 指定。不同车型采用各自的输入目录和结果目录。

源码测试需要解压源码包，在含 `pyproject.toml` 的目录执行：

```bash
python -m pip install -e ".[test]"
python -m pip install numpy scipy
python -m unittest discover -s tests -v
glueplan examples/synthetic --action allocate
```

该正式版的仓库拉取安装测试为 93 项。合成例子包含四个抽象机器人和八条任务，只用于接口上手。

## 最小调用流程

```python
import json
from pathlib import Path
from glueplan import import_station, Planner

station = import_station("station.zip", extract_to="workcells/car_A")
with Planner(station, results_dir="results/car_A") as planner:
    catalog = planner.catalog()
    allocation = planner.allocate(progress=print)
    result = planner.plan(allocation, progress=print)
    Path("run_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if result.get("accepted") and result.get("joint_verified"):
        result = planner.optimize(result, progress=print)
        result = planner.verify(result, progress=print)
        if result.get("accepted") and result.get("joint_verified"):
            planner.export(result, destination="exports/car_A/run_001")
```

未完成时，保存结果对象及完整结果目录，再对该结果调用 `planner.verify(result, progress=print)` 继续。`verify` 执行真实的生成与核验流程。`optimize` 优化已有可执行方案；未完成的挑战不会被标为通过。导出目录中的同名文件不覆盖，另选新的运行目录。

分配优先使用有可达性依据的整段执行候选；候选不足时继续生成。实际 ABB 后端的逆解、进退场、实体净距和共同时间检查由算法运行，不是固定回放。当前实际验证的机器人模型是 ABB IRB4400＋E1。通用候选接口支持不同机器人数量及轴数；新机器人从 CAD 自动求解仍需对应的运动学和几何适配。

## 输出交给工程师什么

输出包含任务归属与次序、统一时间表、逐机轨迹、原始时间采样、5 毫米路径采样、开关胶与状态事件、未完成原因。当前 ABB 输出的外轴以米表示，J1—J6 以弧度表示，时间以秒表示。TCP 为喷嘴延伸后的虚拟目标点，同时输出物理喷口位置、方向和延伸量；不要把两者混作同一位置。

每行有 `motion_mode`、`simulated_gun_on` 和 `is_dispensing`。空行程、加工、等待分别标记。关键事件包括 `AIR_MOVE_START/END`、`DISPENSE_ON/OFF`、`DISPENSE_START/END`、`WAIT_START/END`、`NOZZLE_SELECT` 和 `TASK_COMPLETE`。所有事件与阶段端点都保留，位置相同也不删除。同一步事件按 `sequence` 排序。

实机测试团队接收计划轨迹后，负责生成控制器程序。SDK 不下发动作，也不回读真实开胶 IO。输出保留 `real_gun_io_observed=false` 和 `controller_certified=false`。本阶段交付的是算法和计划数据。

## 当前结果和版本选择

| 项目 | 当前结果 |
|---|---|
| 正式 SDK | 0.1.12rc1 |
| 已验任务数 | 164 |
| 整批加工时间 | 782.918124184499 s |
| 四机同时加工时间 | 1.7833867460932993 s |
| 累计导轨移动 | 112.99721908250143 m |
| 实际公开接口 | catalog → allocate → plan；完整批次另有verify与export记录 |
| 桌面 EXE | 1.3.9，与SDK采用同一782.918124秒批次 |

本版已包含训练后的19013参数时序预约网络，并集成同工站合格时序初值投影及实际空程代价复用。另外781.888386秒的新分配候选虽通过核验，但四机共同加工为0秒，保留为对照；本版默认批次保留1.783387秒共同加工。Windows公开API完整调用覆盖164条；EXE实际检查了导入、便携切换、分配、暂停拖动、四机共同涂胶时段、164条末帧及导出。后续升级同时提供对应wheel、源码、变更说明和实际测试记录。

## 仓库维护

主分支只保留当前正式 SDK 安装包和源码包，过时版本从当前目录删除；历史提交继续提供版本追溯。不改写 Git 历史。删除当前目录的旧文件会减少误选和最新快照的体积，历史对象仍占用 Git 仓库空间。
