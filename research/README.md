# 从工站 ZIP 求解闭门车身连续涂胶路线

## Windows 研究版 SDK 0.1.13.dev58

候选版将工站导入、三项在线学习、七轴路线计算、四机共同时间表和事件导出纳入一次 Python 调用。下方提供的安装包构建方法使用本仓库的源码。现有 EXE 和正式版下载分开管理。

**构建端**使用 Windows x64、64 位 Python 3.12、Git 和 Zig 0.13。在仓库根目录执行下列命令。程序会在临时目录内还原源文件、编译几何模块、生成安装包，结束后自动清理临时目录。

```powershell
python -m pip install "setuptools>=68" wheel build
python research/build_training.py
```

**调用端**只需安装生成的 Windows wheel 及其依赖。无需下载研究源码、手动应用补丁或安装编译器。请使用常规的 64 位 CPython 环境，在工程软件的后台工作线程或独立进程中调用。安装与运行使用同一解释器。

```powershell
python -m pip install .\dist\glueplan_sdk-0.1.13.dev58-py3-none-win_amd64.whl
python -m pip check
```

```python
from pathlib import Path
import glueplan

station = Path(r"D:\inputs\station.zip")
root = Path(r"D:\results")
report = glueplan.train_station(station, root / "job01")
print(report["trained_heads"], report["training"]["revision"])
print(report["scheduled"], report["active"], report["joint_verified"])
print(report["pending"])
```

- 选择导入并自动求解时调用 `glueplan.train_station`。函数内部完成导入，父进程等待子进程结束，标准输出显示进度，发生异常会抛出 `subprocess.CalledProcessError`。仅需浏览工站时调用 `glueplan.import_station`。这两个操作应在应用中明确区分。
- 同一解释器可以先后调用不同工站。每次使用新的结果目录。对同一工站的同一模型库按顺序启动任务。默认目录为 `root/station_models/<identity>/weights.npz`。再次传入相同工站及 `root / "job02"` 时读取上轮权重，按新观测更新。每次完整求解后退出，下一次调用时继续学习。
- 独立实验用 `cold=True`。该模式不读取或更新共享库，只保存本次参数。其他模式可用 `model_dir` 另选模型库，或 `prior` 指定同一工站的权重文件。三者互斥。仅有训练权重不能重建已验路线。
- `training.json` 的 previous、revision、observations、decisions 分别表示初始版本、当前版本、观测数与排序统计。`summary.json` 的 trained_heads 只列本次训练确有参数版本更新的网络。每个网络初训及后续更新均要求当前训练窗口有至少三个正例和三个负例。样本不足时跳过该轮。一次求解不保证三个网络全部更新，更新次数也不衡量性能提升。
- `static_pass` 是具备完整单臂路线的任务和归属，`pending` 是未找到路线的活动任务。`deferred` 由输入工站指定。仅读取 `joint_verified` 为真时导出的 `clock.json` 和 `events.csv`，并核对 `scheduled == active` 才能报告活动集全覆盖。所有结论限于离散仿真。实际控制器程序和现场试验单独完成。

## 本轮新增的求解步骤

默认两轮直接求解后，程序从同一任务中已核验的进场和沿胶段提取腕姿初值，依照候选臂顺序尝试剩余胶路。只考虑满足当前工站约束的机器人。使用原始目标点重新求解并检查整段进退场。extension.json 记录各臂的尝试次数与失败阶段。设 passes=1 时只做首轮直接求解。

共同时间表首次通过后，若存在从相同待机姿态出发并回到该姿态的独立任务块，则在原周期上限内比较其他执行顺序。每台参与机器人都有至少 0.2 秒的开胶段时，候选计划要求一段至少 0.2 秒的全机共同开胶时间。该目标仅用于生成备选方案，先比较周期，再比较全机开胶重叠。任何新方案均需通过机间复核。若工站有额外的开胶顺序限制，不适用此自由换序实验。

该版本尚在研究分支做整车试验。已交付的 dev51 仍对应历史提交 c97c461。下述代码包括多轮续训和单次独立试验两种入口。

## 源码复现实验

在独立 Python 进程中处理一个已注册的 ABB 工站。先按照下方“安装 0.1.13.dev50”准备环境，在 research 目录中编译几何筛查模块。以下命令使用 Windows、64 位 Python 和 Zig 0.13。

```powershell
zig cc -shared -O3 -o separation.dll separation.c
python -B -m unittest test_cold_station test_simultaneous test_transfers test_stroke_repair test_window_batch test_aperture test_passage test_station_learning
python -B -u cold_station.py D:\inputs\station.zip D:\results\run01 --cold
```

输入为可信的 glueplan_station/v1 工站 ZIP，包含机器人、三个喷口的工具注册、车身与车门、原始曲线、轴范围、速度和初始姿态。仅含 CAD 的压缩文件缺少上述定义。该入口针对同一 ABB 臂型、沿车身 X 轴的独立导轨和同一刚性喷头。允许整段任务换序。没有额外的先后约束或必须经过的关胶点。默认每条曲线直接尝试两台符合要求的机器人，随后允许其他合格机械臂通过邻近路线接手。`--passes 1` 限制为首轮。

- 目录必须为空或尚未创建。输入解包后，程序从本次车身重新生成几何索引，检查待机姿态与全部机对。按当前导轨范围、车窗开口及目标位置排列候选臂，独立选取进窗方向与沿胶腕姿。搜索顺序不代表最终分配。
- 完整路线需要有进入、连续开胶和退出三个阶段。由本次已连通的车窗路径继续求解相邻胶路。若入口边未通过细查，在受阻处沿七轴方向作局部调整，复查正向和退出方向，再将修正候选送回完整求解。保留源点序和距喷口 50 mm 的虚拟末端定义。
- 每次重建的静态筛查索引包含车身、底部与关闭的车门，检查车身横移 −1、0、+1 mm 三种工况及自碰，净距阈值 1 mm。静态筛查与原几何检测器独立复核分开统计。关胶转场和多机复核阈值详见下文。
- 程序将合格路线按执行臂排序并尝试关胶直连，以同时刻各臂的位置检查相互干涉。若发生冲突，反馈局部经过时刻并重新排程。未找到共同时间表时保留单臂结果。没有搜索到路线的任务列入 pending，未作绝对不可达判断。

## 三个模块的训练与续训

在研究入口启动一次新工站求解后，模型在首次取得相应标签时自动训练。用同一工站继续时可以从上一轮权重出发。每次都使用新的结果目录。

```powershell
python -B -u cold_station.py D:\inputs\station.zip D:\results\run01
python -B -u cold_station.py D:\inputs\station.zip D:\results\run02 --learn-from D:\results\run01\weights.npz
```

在独立的求解进程中调用下方入口。只浏览目录时仍用 SDK 的 import_station。运行训练入口会同时解包、创建几何场景、训练、分配、恢复、排程和导出。

```python
from cold_station import train_station
report = train_station(r"D:\inputs\station.zip", r"D:\results\job01")
print(report["active"], report["scheduled"], report["joint_verified"])
```

默认模型库在本次结果文件夹的同级 station_models 目录内。每个工站标识对应一个 weights.npz。首次运行时自动训练。再次传入同一工站并改用 job02 时会自动加载同一模型库的权重，重新生成路径。解算完成后退出。请为每次求解提供空结果目录，避免使用自动清理的临时目录保存模型库。

* --cold 用于独立求解。它隔离共享模型库，所有新参数只写入此次结果目录。
* --learn-from 指定某一次训练的权重文件，输出仅在本次目录中。
* --model-dir 另设共享模型库的根目录。以上三个选项互斥。更换工站标识后重新学习。

| 模块 | 样本与网络 | 如何使用 |
|---|---|---|
| 分配 allocation | 16 维工站相对特征 → 12 个隐藏单元 → 1 个分数 | 每个工站先采集一次中点试探标签，结合导轨运动与预计负荷确定第一次搜索和备选顺序 |
| 恢复 recovery | 7 个轴变化、7 个相对中心偏移、连接位置、人工调姿先验、先验与腕部运动的交互、轴运动耗时共 18 维 → 12 → 1 | 当可沿已验证入口连接新路线时，按分数调整候选顺序。以局部干涉和完整连接结果更新。每 64 条记录或组末训练一次 |
| 时序 coordination | 两台七轴状态和基座纵横距离，每时刻 16 维，连续 8 个时刻 → 12 维编码 → 时间注意力汇聚 → 1 个分数 | 从机间近接区域和分离样本学习，比较两种通行顺序的风险，提供 CP-SAT 初始建议。实际干涉通过约束反馈处理，所有机对仍须离散检查 |

人工调姿先验来自 SDK 的 human_turn 网络，推理只使用曲线几何。它在本次训练中保持固定。三个工站网络分别训练自己的全部层。时序输入以 50 ms 采样，在待评估时刻前 300 ms 截止。模型估计的是进度空间内的近接风险。初始建议可能被求解器更改。

`weights.npz` 是单个数值文件，保存当前工站标识、三个网络的参数及修订号。每次以临时文件写入后替换上一版。`training.json` 中 previous 和 revision 表示进入工站时及本轮最新的训练次数。observations 是当前求解采集的样本数。没有相应冲突或正负样本不足时，某些网络可能尚未更新。决策统计中的 changed 对分配表示联合优化引起的首选臂改变，对恢复表示首个候选改变。时序的 scored 统计每轮给出先后建议的总次数，changed 统计同一时间表内与上一轮相比发生反转的建议数量，无法从建议数推断节拍收益。

可用 `python -B -m unittest test_station_learning` 检查网络参数更新、跨工站隔离、序列历史截止时刻和样本不足时的行为。未附带任何实际车型的权重、轨迹或人工作业数据。正式控制程序和 EXE 不在本目录变更范围。

### 固定模型目录

在工程软件中，将下例的 D:\models 作为长期保留的模型目录。每次求解给一个空结果目录，并使用同一个模型目录。工站标识来自 SDK 导入结果。第一次从零训练，同一工站再次启动时自动读取上次保存的参数。其他工站单独保存。程序每次更新后只保留该标识最新的权重，求解结果副本仍在对应结果目录下。

```powershell
python -B -u cold_station.py D:\inputs\station.zip D:\results\trial01 --model-dir D:\models
python -B -u cold_station.py D:\inputs\station.zip D:\results\trial02 --model-dir D:\models
```

仅允许一个进程同时更新同一工站的模型目录。检查 training.json 中的 previous 与 revision 即可区分首次训练和继续更新。指定某个权重文件时用 --learn-from，二者互斥。独立求解使用 --cold。

## 同批时序反馈

排程器沿用上一轮的累计等待建议，并在增加冲突约束后重新计算交会区通过次序。八个历史位置的编码输入在同一组单臂轨迹上保持不变。模型更新后重新打分。约束求解器可以选择其他可行次序。建议变化、实际采用和最终节拍应分别统计。

在同一 2.8 m 行程工站，固定独立求解产生的 154 条七轴轨迹。基准排程、加入时序网络、使用自动续训的时序网络三次均在第 9 轮通过。两次训练分别采集 1,163 条观测，续训时 208 个交会区共计算了 1,872 次通行建议，轮间有 13 次次序反转。三次最终指令与时间相同，节拍均为 228.563 s。此处的时序试验重用了单臂轨迹，独立求解的原始版本为 9be36c2，另有 10 条胶路未覆盖。

## 与人工编程顺序比较

`python order_study.py source_station.json fleet.json endpoints.csv` 读取同一工站的源任务和已核验四机时间表，固定胶路点序，计算各臂相邻胶路终点到起点的直线距离。只比较相同任务集合。对两种归属分别求一次以距离为代价的有向顺序，作为转场候选。输出不含进退场轨迹和共同时间核验，不能用该距离换算现场节拍。

`python matched.py run01 comparison01` 读取已完成的单轮研究批次。先固定原始程序与本次求解中执行臂相同的胶路，复用相同喷口、七轴沿胶姿态和运动时间，再按源程序行序、端点距离与关节运动时间三种代价比较访问顺序。仅在前后任务的关胶姿态完全相同时拼接。三组都要从待机位出发并回位，采用相同的共同时间表核验。每组输出 chains.json，通过后才生成 clock.json 和 events.csv。对照组复用的是源程序顺序，不能当作控制器现场计时。


## 固定任务链的交会冲突修复与对照

当局部关胶等待搜索未得到可行共同时间表，研究入口会尝试整体平移各臂的任务链。此时给每台机械臂一个非负的启动时差，保留所有相邻指令的时间间隔，要求各臂从同一待机姿态出发并返回各自的起点。默认启动步长 5 s，按 312.5 ms 的间隔筛除不合格的成对时差。CP-SAT 先最小化最后一台回位的时间，再减少各臂启动等待之和。对所得时间表逐节点及不超过 25 ms 的中间时刻检查各机对。若有新的干涉，排除该机对出现干涉的启动时差，继续求解。只有整批通过后才生成 clock.json 和 events.csv。时间表中 starts 为启动时间，screen 为各机对筛查数，excluded 为实际被复核排除的时差。保留启动时间法的独立入口以便公平比较不同任务顺序。

```powershell
python -B -m unittest discover
python -B matched.py run01 offset5 --launch-step 5
python -B matched.py run01 offset25 --launch-step 2.5
```

传入相同的、已完成的首轮单臂求解目录，分别使用两个新的输出目录。每次分别产生 source、endpoint、time 三组。每个机械臂的原始顺序取自一个来源文件中的开胶行号。仅比较原任务归属未改变的胶路。上述两条命令统一采用启动时差策略，省略 --launch-step 可单独对比局部等待策略。

在 2.8 m 行程的独立单臂求解批次中，与原程序执行臂一致的 143 条路线用于访问顺序对照。两种启动步长下，按源程序顺序、端点距离与七轴关胶时间重排的仿真周期分别为 771.436、554.300、513.643 s 和 768.936、549.300、501.143 s。三组固定喷口及各条沿胶七轴指令。局部等待单独试验中，七轴时间组 327.393 s，其他两组在 48 轮内未通过。原工站人工指令的实际运行时间仍须由控制器测量。

## 导轨识别和现场学习

使用 `cold_station.py` 会按工站输入自动启动本次求解。单独调用 SDK 的 `import_station` 仅解包。工站目录中 `shared_rail_inputs/execution_robots.json` 的每台机械臂记录决定实际运动范围。

| 输入 | 含义 |
|---|---|
| world_from_base_zero_m | 外轴理论零位时的基座齐次变换 |
| e1_world_displacement_per_m | E1 正向每移动一米产生的世界坐标位移，当前解析模型接受正、负 X |
| fixed_e1_interval_m | 滑座中心在 E1 下的硬区间，单位为米 |
| rail_id | 实体导轨标识。同侧独立导轨分开登记 |
| initial_q7 | 导轨位置与六轴初始角，单位分别为米和弧度 |

`rail_layout.json` 保留现场参考行程和各台实际计算行程。由零位、方向和 E1 两端值求滑座在世界坐标下的 X 区间。共线的两段分别标注相接、分离或重叠。相接的两条独立导轨不能越界。共用同一轨道的多滑座需要额外的先后顺序及间距规则，当前入口不处理该工况。工站需提供登记数据，CAD 外形本身无法确定控制器零位。

**本次求解的 16 → 12 → 1 网络。** 输入为目标点及入口在导轨上的相对位置、待机到入口的相对位移、入口越界距离、行程与臂展比、目标相对入口的三维偏移、开口半径、基座侧向距离、胶路长度与三轴跨度、沿胶和进场方向。距离按行程或臂长归一化。每个机械臂与胶路组合以轴向喷口试探最多三次中间工艺点。至少一次逆解满足限位及静态筛查时标为正。已有尝试但未命中标为本预算下的负样本。没有候选初值的组合不参与训练。标签只对应本次探测。

每轮独立求解从固定随机种子初始化，按正负样本均衡的交叉熵更新隐藏层和输出层。每类至少三条观测才启动训练。网络只学习本次工站的中点试探结果。输出层分数用于调整优先次序。CP-SAT 先压低最大的预计单臂工作量，再在同一上限下减少估计风险与导轨位移时间。工作量暂按胶路长度除以涂胶限速加两倍到中间姿态的轴运动时间下界估算，未得姿态时使用到入口的导轨时间估计。首轮优先选择试探成功的执行臂。没有成功观测时保留几何排序第一项。未完成的路线继续尝试下一台合规机械臂。

`observations.json` 记录每个候选的输入、试探次数、结果及评分。任务和机械臂编号仅用于追溯。`learning.json` 记录样本量、是否训练、首轮尝试数量和预计负荷。分配网络保存于 weights.npz 的 allocation 分组。`search.json` 保存候选次序，`summary.json` 才包含进入单臂结果的实际归属。文件中的预计负荷无法替代共同时间表。

可运行 `python evaluate_rails.py D:\results run01 run02`。两个子目录需已有 observations.json 和训练权重。仅评估含观测的车窗区域。每次留出一个窗口的样本，同时从训练集删除这些胶路在所有其他机械臂上的样本。输出 held_out.json，含排序 ROC AUC 和到入口相对位移的对照结果。该指标评估中点试探的排序能力，完整轨迹与节拍另行计算。

## 结果文件

| 文件 | 用途 |
|---|---|
| input.json、search.json | 工站标识、导轨范围、初态、准备时间、车窗与候选顺序 |
| search-*.json、progress.json | 每组结束时记录尝试、完整单臂路线与剩余任务。此处的 static_pass 仅为静态筛查 |
| chain-*.json | 各机器人拼接后的独立时间轴，尚未纳入多机冲突修复 |
| summary.json | 本次求解的最终状态、待解任务、分配、实际进入时间表的条数和计算耗时 |
| clock.json、events.csv | 共同时间表通过后写出。七轴指令、各机对距离、工艺事件、虚拟末端和喷口位置 |

整批覆盖要求 summary.json 同时满足 joint_verified 为 true、scheduled 等于 active、pending 为空。若只关心部分任务，先核对 scheduled 及任务编号。deferred 单独列出。JSON 中位置为米、角度为弧度，CSV 中为毫米和度。时间单位为秒。wall_s 为计算耗时，report.makespan_s 为仿真节拍。controller_certified 始终为 false。

四机接口回归采用四条已有轨迹，首轮检测到 6.958 mm 的近接，时序反馈后第二轮通过，得到 578 行事件和轨迹记录。该回归仅检查排程和导出。另行启动的短行程空目录实验从原始工站 ZIP 直接求解。

## 关胶转场与共同开胶时间规划

本目录在 `0.1.13.dev50` 研究环境调用。安装包和正式 EXE 的默认入口保持原状。以下方法只处理虚拟 TCP 的仿真时间表。工站原始数据、轨迹和用户坐标不随研究代码上传。

## 两种任务顺序

- `transfers.route_transfers` 处理本次求解中已核验的单机闭合路线。每条路线由 air、glue、exit 三段组成，共用同一驻留位，允许任务换序。先以七轴速度上限估计转场用时，再用 CP-SAT 求有向回路。只对回路选中的转场进行速度和净距细查，将失败连接替换为原路径的公共姿态衔接。返回路径和所用直连的任务对。此时仍须做多机复核。
- `transfers.shorten_transfers` 适用于已有执行顺序。只替换连续两次开胶之间的可选空程。等待与停稳段保留。两种方法都要求同一刚性装配、关胶后可切换喷口且无需更换工具。不得提供必须经过指定退刀点的受限任务。
- `simultaneous.synchronize` 接收按机器人编号组织的路径。每条含 time_s、q7、events。时间单位为秒，E1 为米，六个轴角为弧度。horizon 为整批时间上限，common_s 为所有输入机器人至少一次连续共同开胶的时长下限，默认 0。保留停驻的同伴参与干涉检查。若有不参与加工的机械臂，common_s 应为 0。
- order_limit 默认为 1。仅在允许完整组换序、没有额外工艺先后约束时设置为大于 1 的数。仅在同一待机姿态的退出与下次进场之间切分。对各组序先按粗采样的冲突区安排先后，再用实际时间轴检查。对冲突时刻回写通过顺序约束。若没有找到通过方案则返回 None，调用方保留原核验结果。
- 净距回调 clearance(tool,q) 必须计算工具、车身偏移工况和自碰，单位为米。duration(tool,a,b) 必须先通过完整速度检查，按秒返回，失败返回 None。直连的离散检查步长上限为 25 ms、E1 4 mm、关节 0.01 rad，近阈值处进一步细分。静态净距下限 1 mm。pose(robot,q) 与 distance(a,b) 使用全装配，最终复核所有机对、指令点和不超过 25 ms 的中间采样时刻，净距下限 7 mm。
- 返回的 paths 保存最终顺序和关节数据，report 保存最小距离与末机完工时间，block_order 保存各臂组序。通知回调只报告候选冲突。若自行修改轨迹或启动时间，应针对修改后的时间表重新计算。

```python
from transfers import shorten_transfers
from simultaneous import synchronize

new = {}
for r, path in source_paths.items():
    new[r], links = shorten_transfers(path, clearance_by_arm[r], duration_by_arm[r])
trial = synchronize(new, pose, distance, horizon=deadline_s, common_s=0.)
if trial is not None:
    accepted = trial
```

在 research 下执行 `python -m unittest test_transfers test_simultaneous test_stroke_repair test_window_batch test_aperture test_passage`。36 项单元测试另有同车身仿真对照。

## 2.8 m 仿真对照

|范围|原节拍 / s|优化后 / s|导轨合计 / m|最小机间净距 / mm|
|---|---:|---:|---:|---:|
|后部 61 条|273.596|141.139|61.388 → 31.811|12.387|
|后部 62 条|284.096|155.139|62.084 → 33.964|19.792|
|整车增量 158 条|298.052|284.223|124.467 → 120.149|7.553|

前两组由输入车身和原始胶路独立求解后部 68 条任务。修复沿胶插值干涉后多完成一条。两台前臂停驻，并参与六对机间检查。第三组保留已有沿胶指令和顺序，替换关胶转场并重新预约。三组均保持各自任务集合与开胶段七轴指令，仿真节拍的变化来自空程与等待。表中三组优化结果的四机同时开胶时长均为零。整车增量批次使用快速几何筛查，不能作为整车空目录结果。

## 沿胶采样点之间的干涉修复

在 `research` 目录通过 `window_batch.recover_window_group` 调用。输入仍为工站的车窗、机械臂、胶路、停靠位置、轴速上限及净距和用时函数。仅在 `recover_trip` 返回 `refine` 且该任务未通过其他连接时，调用 `stroke_repair.repair_process`。从相邻姿态之间的干涉位置向两端扩展，沿保持末端位置的一阶关节变化方向调整导轨和腕姿，再将各点求逆解投回原胶路。优先尝试小幅调整，必要时扩大范围。该分支适用虚拟末端位置约束，未额外固定喷射方向。

输出仅为新的沿胶候选。重新连接进退场并调用完整单机检查，通过时 `attempts` 中记录 `method=stroke_repair` 和 `stage=static_pass`。使用 `reserve_chains` 安排启动时刻并检查所有机对。启动搜索达到次数上限只代表此轮没有排出时间表。后部 61 条独立试验将 0.5 s 步长下的搜索上限由 480 提至 2200，得到 R11 延后 119 s 的可行安排，尚无同时开胶区间。该例和以下整车增量实验分开统计。

在 2.8 m 短行程的单条修复试验中，轴向喷口沿胶节点之间的干涉经两轮局部调整消除。加入原有 157 条候选后，158 条的共同时间表从 332.214 s 调整到 298.052 s。六对机间最小采样距离 8.764 mm。该批次采用快速静态几何筛查，复用了先前路线，不能代表整车从零求解或实机测试。

在已安装本分支研究依赖的环境中从仓库根目录执行 `python -m unittest discover -s research -p test_stroke_repair.py`。

# 车窗通道搜索与多机协同调时

本目录用于开发测试。工程接入请按[交接说明](../ENGINEER_HANDOFF.md)选择版本。根目录的安装包保持不变。

## 成组恢复与四机复核

[window_batch.py](window_batch.py) 与 [prefix.py](prefix.py) 供 Python 开发测试。安装下方 dev50 后进入 research 目录，执行 `python -m unittest test_window_batch test_aperture test_passage`。这组研究函数要由调用方显式使用。正式 EXE 和默认 solve_fleet 流程沿用原版。

- 将原始有序 XYZ 曲线按当前机器人的准入条件和同一车窗分组。每条胶路保留原开胶方向。相邻曲线只提供逆解初值。候选喷口须属于同一机械臂的同一实体装配。
- 从已注册的工作区域选择开口。先用轴向喷口求解，再对高位任务尝试不同喷口和腕姿。局部连接失败后，在本次通过的关胶路线中搜索可共用的起始段。若使用等效腕姿，每个点的工具变换须相同，仍要重查实体净距。
- `recover_window_group` 的 clearance(tool, q) 输入喷口标识与七轴状态，返回自碰和车身各位移条件下的最小净距或保守下界，单位为米。duration(tool, a, b, gun) 返回已通过速度检查的段时长，无法满足速度限制时应抛出异常。speeds 依次是 E1 速度和六轴角速度，单位为 m/s 和 rad/s。该接口采用 1 mm 实体间隙、1.5 mm 虚拟末端位置容差，基于原始曲线点序检查插值轨迹。
- 输出 trips 为本次完成进场、沿胶及退出检查的单臂路线，pending 保留未完成任务，missing_strokes 列出尚未得到沿胶候选的任务。attempts 记录连接与复核结果。proposals 可供复算。通过记录只适用于本次输入、净距函数和时间参数。
- `add_excursions` 只接收当前四机时间表 pending 中的任务。调用方须确保工站一致、同一实体喷头、允许换序和中途不回位。base 需要提供 paths 和 pending。pose 与 distance 使用 SDK 的全装配放置和机间距离接口。新增路线先做启动预约，再合入原时间表，每个指令节点和不超过 25 ms 的中间时刻都要复核机间净距。失败返回 None。默认不改动原等待，只有调用方传入 movable(paths) 时，才可释放其列出的非工艺等待。算法输出的七轴位置按 E1、J1 至 J6 排列，单位为米和弧度。

```python
from window_batch import recover_window_group
from prefix import add_excursions

result = recover_window_group(
    robot_id, opening, plane, permitted_curves, registered_tools,
    park_hold, speeds, clearance, duration)
if result["trips"]:
    merged = add_excursions(
        base, {robot_id: list(result["trips"].values())}, pose, distance)
    if merged is not None:
        print(merged["report"]["makespan_s"], merged["pending"])
```

试验记录。2.8 m 行程下，从工站原始输入独立求解后侧高位的 10 条胶路，其中 8 条通过快速静态筛查及共同时间复核。每侧 4 条、其余两机待机，末机回位 65.223 s。该小组用于考察跨侧穿窗和换喷口，不能外推整车结果。

## 从工站几何生成关胶穿窗候选

[aperture.py](aperture.py) 使用 dev50 研究接口。在 research 目录执行 `python -m unittest test_aperture test_passage`。车身、初始七轴位置、外轴上下限和开胶曲线全部由调用方提供。解析几何部分面向现有 ABB 机械臂、沿车身 X 轴平移且基座局部 X 反向的安装方式。所有长度用米，角度用弧度。

1. `side_openings(arm, samples)` 输入车系下车身各部件的 N×3 顶点数组列表，输出当前侧开口中心 X、Z、投影半径及侧面参考 Y。投影中疏松区域只用于引导搜索，完整车身、工具和自碰检查仍由调用方提供。选择与任务同一工作区域且在行程内的开口。
2. `strokes(portal, curves, limit, cap)` 对已按执行侧筛选的原始胶路搜索直喷口候选，返回胶路标识与有序七轴位置。curves 为任务编号到 XYZ 点列的映射。limit 限制参与搜索的胶路数量，cap 限制返回的候选数量。喷口、喷距和轨道定义从 arm 读取。其他喷口可由上层提供同一喷口的一组沿胶候选。
3. `window_entry(opening, plane)` 返回可传给 `glueplan.fleet_repair.recover_missing` 的 entry_solver 回调。回调从本轮首个关胶节点搜索喷头、腕部和前臂穿窗姿态，再尝试接通沿胶候选。每个组绑定同一执行臂、喷口和车窗。多侧批次须依据当前 arm 选择开口。budget 限定此回调内的净距查询次数。用尽时返回未连接，保留后续更换开口或姿态的机会。
4. `joined=True` 表示已提出连接。调用 `recover_trip` 复查连续胶路、完整进退场和速度，再由 `reserve_chains` 与 `check_peers` 核验共同时间。未分配的初始待机使用两个相同的七轴节点和一个覆盖全时域的 hold 事件，task、tool 均为空。wait 专用于任务间等待。

示例展示如何单独调用研究回调。clearance 接收七轴向量，返回机器人与车身和自身之间的最小许可净距，单位为米。models 仅使用本次工站数据生成。

```python
from aperture import Portal, strokes, window_entry
from glueplan.pose_ranking import OnlineAirRanker

portal = Portal(arm, opening, plane, lambda q: clearance(q) >= .001)
models = [dict(task=k, robot=robot_id, tool=tool, process=trace)
          for k, trace in strokes(portal, curves, limit=24, cap=5)]
hit = window_entry(opening, plane)(
    path, models, arm=arm, clearance=clearance,
    weights=OnlineAirRanker(), budget=22000)
if hit and hit["joined"]:
    proposal = models[hit["mode_index"]]
    seed = dict(robot=robot_id, tool=tool, bridges=[hit["bridge"]])
    # 将 proposal["process"] 作为 recover_trip 的 process_hint，另传源胶路与 seed。
```

## 穿窗通道复用与关胶时序优化

[passage.py](passage.py) 是基于 dev50 的研究接口。安装下文 SDK 后，在 research 目录执行 `python -m unittest test_passage`。无需修改 EXE 或重新安装工程版。此接口接收求解器生成的动作，不附带任何车型、胶路编号、轨迹或人工站位。

1. `roll_bridge(left, right, angles, bounds, edge_clear)` 在两个关胶姿态之间尝试绕第六轴转动工具。轴序为 E1、J1 至 J6，单位为米和弧度。angles 由调用方给出，bounds 为七组上下界，edge_clear 必须检查连杆和完整喷头在每段运动中的车身与自碰间隙。成功返回两个中间点，失败返回 None。沿胶姿态和胶路方向保持不变。
2. `shared_passage(trips)` 接收同一台机械臂已经核验的闭合单条路线。每条包含 time_s、q7 和 events，事件依次为 air、glue、exit。仅适用于允许自由排序、无需中间回位、使用同一实体工具的任务组。连接只发生在完全相同的关胶七轴位置。以两条胶路可省去的往返时间作为有向边权，12 条以内用子集动态规划求最大累计节省，较大的组用贪心扩展。返回组合指令、顺序及节省时间。组合结果需要重新排程并作多机复核。
3. `retime_passage(fleet, movable, pose, distance)` 的输入必须包含 paths 和已通过的 report。movable 按机器人编号列出允许重新安排的等待事件下标。只允许释放无任务标签、静止且工艺允许移动的等待，禁止释放工艺停留或设备互锁。pose 和 distance 与 SDK 的 check_peers 接口一致。算法在成对进度图中求通行顺序，将核验失败的时刻反馈为新的先后约束。仅在全部机器人对复核通过且完工时间缩短时返回新方案。对照实验遍历所有指令节点，时间采样间隔不超过 25 ms。

```python
from passage import shared_passage, retime_passage

route, stats = shared_passage(reviewed_trips)
# 将 route 接入共同时间表并通过 SDK 的 check_peers 后，再调用下行
updated = retime_passage(reviewed_fleet, releasable_indices, pose, distance)
```

**研究数据**　2.8 m 行程的同一组 149 条候选中，分别有 9 条和 10 条共用两侧通道。保持任务、指令运动和沿胶顺序不变，重排等待后，末机回位时间由 310.066 s 降为 252.627 s，三台同时开胶 4.569 s，四台同时开胶 0 s。六对机器人最小采样净距 7.899 mm。该组基于以前的 130 条时间表增量构建，部分新路线仍待原车身检测器复核。实验数据不计为空目录独立求解结果。

## 安装 0.1.13.dev50

将 [dev45 源码](../glueplan_sdk-0.1.13.dev45-source.zip) 解压至空目录，把[合并补丁](dev50-recovery.patch)放在上一级。在新的 Python 环境中进入包含 pyproject.toml 的目录。无须安装历史补丁。

```powershell
git -c core.autocrlf=false apply --check ../dev50-recovery.patch
git -c core.autocrlf=false apply ../dev50-recovery.patch
python -m pip install ".[geometry,solver,export]"
python -c "import glueplan; print(glueplan.__version__, glueplan.__file__)"
```

| 文件 | SHA-256 |
|---|---|
| 基础源码包 | `86a52283e2d1948fce4bac1ddd76197633db2681c84968f416fc03de77cbec84` |
| 合并补丁 | `ab2d5bf7779647ef63c7aa8ef42a7ccd2eb3a2d0b7bf373a4c9c43ef7be8fe52` |

本次在原始压缩包上应用补丁后，533 个文件与安装测试所用源码逐一一致。安装环境通过 1,452 项运行测试和 43 项训练相关测试。

## 空目录启动

以车身中面为 Y=0 的工站为例，长度单位为米。将 station.zip 换成实际的工站文件路径。独立求解需要新的解包目录和空结果目录。中断恢复使用同一输入、同一版本、同一求解参数和该次运行的目录。

```powershell
python examples/solve_station.py station.zip results --extract-to station --fleet --online-connection-rank --continue-on-plateau --plane-y 0 --export delivery
```

## 按运动进度协调让行

`src/glueplan/progress_retiming.py` 在 `station_fleet.py` 的首次排程和独立调时流程中共用。调用 `Planner.retime_fleet` 时将已复核的原生导出目录作为 source，另指定空目录 destination。若从原始工站求解，直接沿用上面的命令。

- 每台机器人按自身运动进度建立一条时间轴。两轴交点表示两个不同机械臂各自到达一个位置。用完整机械臂装配计算这些组合的净距，在接近的组合中提取连通区域。8 mm 只是初筛值。
- 对每个区域比较两种先后通过次序。保留决定时间约束的边界点，CP-SAT 以末机完工时间为目标，按 50 ms 步长分配累积等待。初筛留出 200 ms 的时间余量。待机位置以外的既有停留和带任务标签的等待保持不变。
- 在共同时间表上检查全部指令节点和至多 5 ms 的插值采样。出现小于 7 mm 的机间净距时，将冲突时刻对应到两台机械臂各自的运动进度，再增加先后次序约束。达到尝试上限、未得到更快计划或已存在全臂同涂时保留原表。
- 进度回调含 `progress_conflicts` 和 `progress_clock`。采用新时间表时，`progress_retiming` 中的 `rounds`、`feedback`、`saved_s` 分别记录排程轮数、反馈次数和节省秒数。

在 2.8 m 组原有 129 条路线的局部试验中，已安装的 dev50 调用同一时间调整函数，经 9 轮排程和 17 次冲突反馈将周期从 216.806 s 降至 205.056 s。四台机械臂的分配、任务顺序及移动段保持不变，最小采样净距 8.121 mm。四机同时开胶仍为 0 s。该组使用现成轨迹，未计入空目录实验。执行 `python -m unittest discover -s tests -p test_progress_retiming.py` 复测固定顺序、采样间冲突、原表保留和时间调整。

## 入口与腕姿恢复步骤

1. 从本轮未分配的沿胶轨迹中筛选满足执行臂、导轨和工艺限制的候选。以喷口空间距离和七轴运动时间下界寻找邻近的关胶姿态，重复的连接只检查一次。对符合轴线条件的腕部，还会比较整段等效转角。每个沿胶节点都要保持喷口位姿。
2. 对每条任务优先保留第一条通过单机检查的完整进退场方案。按接入位置从后向前插入，避免改变前面记录的接入点。相邻路线的加工顺序保持不变。
3. 以末机完工时间最短为目标，在 0.5 s 的出发间隔上调整待机等待。发现冲突后，从候选中排除对应运动对的相对启动时刻。最终按至多 5 ms 的间隔检查所有机器人对，机间阈值 7 mm。
4. 共同时间表通过后，整组任务写入续算点。摘要中的 `wrist_recovered_tasks` 包括改变入口而沿用原腕姿的任务。未排入批次的任务继续按原流程搜索。预算耗尽只表示本轮没有找到合格解。

入口位于 `src/glueplan/station_fleet.py`。关节等效、入口排序和时序调整见 `src/glueplan/wrist_reservation.py`，进度保存和续算见 `src/glueplan/fleet_repair.py`。

```powershell
python -m unittest discover -s tests -p test_wrist_reservation.py
python -m unittest discover -s tests -p test_stroke_batch.py
```

## 实验依据

同一车身每臂 2.8 m 行程，从已有 126 条时间表和 28 条沿胶候选出发。按轴时间和空间入口两种方法分别生成 267、112 个连接候选，前者复核 267 个，后者在每条首次静态通过后停止，首轮复核 106 个。两组各有两条静态通过，共同一条。固定相同 128 条任务，等效腕姿两种顺序均为 219.806 s，改换入口并重新安排顺序后为 217.306 s。合并两组可行任务后，129 条计划为 217.806 s。数据来自同一工站的分支实验。独立求解请按上述流程使用新的结果目录。

以上数据来自[此前分别测试入口与时序的研究](https://github.com/zzRakanzz/robot/tree/a03edc478d67ae3a3fc0adeb5df70fb52087c614/research)。开发版的整车独立启动、局部恢复及真机结果分别统计。仓库中只维护通用算法和测试，工站资产和加工轨迹在本地保存。
## 自动接入复测

在相同 126 条起始路线与 28 条沿胶候选上，dev49 的多机恢复函数完成 106 次空间入口、242 次关节时间入口尝试。程序自主接入 3 条，在 337 轮排程中排除 1,351 个相对出发时刻。与分步求解相比，最终任务集合相同，129 条的仿真节拍从 217.806 s 降至 216.806 s。六对机器人最小采样净距 12.648 mm。三个通过方案均沿用了原沿胶腕姿，新增覆盖来自入口选择与联合调时。

该测试在首次批量接入后结束，剩余 35 条待处理。两台同时开胶 37.995 s，三台和四台同时开胶均为 0 s。此处计算的是开胶区间重叠。该实验未从空目录开始。

## 三个网络的输入、训练和决策

对一个已注册工站，调用 `train_station` 会依次完成几何试探、分配、完整路线恢复与协同排程。直接调用 `import_station` 只加载工站。导轨跨度、起点与车身间距由工站注册数据给出，当前求解器使用沿 X 轴运动的独立导轨。

| 决策环节 | 输入与网络 | 训练标签 | 决策位置 |
|---|---|---|---|
| 执行臂分配 | 16 维相对几何特征 → 12 维 tanh → 标量 | 限次试探中是否找到满足净距的姿态 | 先最小化最大预计负荷，再以失败风险与导轨时间选择方案 |
| 关键位置恢复 | 18 维连接特征 → 12 维 tanh → 标量 | 对应连接能否通过进场、沿胶与退出检查 | 优先尝试得分高的入口和腕姿 |
| 共同时间修复 | 8 个时刻 × 16 维双臂状态 → 逐时刻共享 12 维 tanh → 时间注意力汇聚 → 标量 | 两臂在对应进度组合是否近接 | 比较两种先后次序的风险，给排程求解器提供初值 |

分配网络使用轨道相对位置与跨度、车窗相对位置、车身与基座距离、胶路长度与范围、进场方向等信息。恢复网络使用七轴位移与终点距关节中心的相对值各七维，另加入胶路进度、人工转向先验分数、该分数与腕部运动时间的乘积、七轴最长运动时间。协同网络按 50 ms 间隔读取候选交会前 650 到 300 ms 的两臂七轴状态以及纵向差与横向间距。每个时刻都使用同一组映射参数，归一化注意力权重决定各时刻对交会判断的贡献。

三个网络各自采用类别平衡的交叉熵。首次拟合 100 步，后续更新 25 步。每次拟合保留本轮最近 2048 条观测，正负样本均达到三条才更新。恢复网络每收集 64 条样本尝试一次更新，并在阶段结束时处理剩余样本。后期从相邻胶路迁移腕姿时，直连干涉与完整复核失败计入负样本，完整通过计入正样本。仍待细化的沿胶轨迹和没有尝试的候选不参与连接监督。

同一工站持续优化时，每次指定新的结果目录和相同的 `model_dir`。程序按工站摘要读取并保存 `weights.npz`，同一工站同时只运行一个写入任务。独立实验使用 `cold=True`，省略 `model_dir` 和 `prior`。检查 `training.json` 中的 previous、revision 和 observations，可区分载入权重、实际更新和仅采集样本三种情况。续训由下一次调用触发。权重更新是否改善覆盖率或节拍，需要比较相同输入和相同任务集合的结果。

## 中断后接着求解

首次独立实验使用空目录。工站 ZIP 应保留到任务完成。

```python
from glueplan import train_station

source = r"D:\stations\example.zip"
job = r"D:\jobs\example-01"
result = train_station(source, job, passes=2, cold=True)
```

若工作进程意外退出，确认该任务已停止，目录中有 `checkpoint.json` 且没有 `summary.json`，再单独执行下面一行。保持 SDK 版本、工站输入、求解轮数和权重来源不变。

```python
result = train_station(source, job, passes=2, cold=True, resume=True)
```

| 方式 | 结果目录 | 可读取的训练与路线信息 |
|---|---|---|
| 独立求解 | 新目录 | 从工站数据开始，不读取以前任务的权重和路线 |
| 同轮恢复 | 中断的原目录 | 读取该任务最后完成分组的参数、训练样本、已验单臂路线和已完成的转场 |
| 跨轮续训 | 新目录 | 指定相同的 model_dir，读取该工站上次保存的权重，重新生成路线 |

工站准备结束、每个窗口分组结束、追加恢复结束及各臂转场完成后都会更新断点。中断时正在计算的分组、尚未完成的追加恢复或共同时间排程需要重新执行。首个断点生成前中断时换用新的空目录。保留完整任务目录，包括解包工站与各分组文件。恢复时核对输入摘要和已登记文件的散列值。

完成后查看 `summary.json` 中的 `resumed`、`joint_verified`、`scheduled` 和 `pending`。恢复任务的 `wall_s` 累计到最后断点，再加恢复后的计算时间，不含停机等待及上次断点后未保存的计算。统计整次试验的实际用时时，应另记每次进程的起止时间。完整批次的交付依据是共同时间核验记录，单臂路线数量仅供跟踪进度。

## 车身前后端受阻胶路恢复

当求解轮数至少为 2，且常规入口、换臂和邻近姿态迁移后仍有未分配胶路时，求解器自动检查目标相对该侧最前和最后车窗的位置。仅在两者纵向范围以外启动腕部反求。算法沿工站登记的喷口逐一计算虚拟末端至腕部的距离，向车身端部采样腕部候选，求解两个方向的导轨位置与肘部姿态，再沿原曲线向两端求解。喷口方向、安装位姿和导轨范围均来自当前工站。

恢复网络对本次已通过的进退场与新轨迹之间的连接排序。检查覆盖车身、自碰、完整往返及关节运动。行程离目标较远仅推迟试探次序。直接连接失败时，继续从已验动作与目标胶路两端搜索中间通道。没有训练出恢复网络时，使用关节运动时间作为排序依据。

在 extension.json 中按 method 区分 wrist（直接连接及局部修复）与 indirect（中间通道搜索）。strokes 记录已沿胶的候选数，static_pass 表示形成单臂完整路径。四机共同时间复核仍是独立步骤。该方法保持原胶路顺序和位置，未写入人工指定的任务归属、关节角或喷口编号。

## 狭窄空间的喷嘴姿态反求

两轮求解仍有缺口时，沿每条剩余胶路按当前曲线取点，从登记的喷口与虚拟末端计算腕部位置。先检查喷嘴在车身横移 −1、0、+1 mm 下的净距，再对通过者求导轨、肩肘及腕部角度，沿原始点序向两端跟踪。该分支覆盖车窗范围内外的未解任务。腕轴分解采用现有 ABB 机器人的 XYX 轴序。

对每个允许的执行臂和已注册喷口，至多试探 4096 个低差异样本。每个喷口取得 4 个连续候选或检查 10 个全臂无碰姿态后转入连接阶段。恢复网络利用本轮已通过的往返路线排序连接点，直连受阻后再试双向通道搜索。extension.json 的 tool 与 tool_bridge 分别记录上述两步。strokes 大于零只说明存在沿胶候选。需结合 summary.json 的 scheduled、pending 和 joint_verified 判断实际覆盖范围。训练以本轮直接连接结果回写恢复网络，未连接的候选不进入共同时间表。

## 侧向撤出与抬升恢复

当喷嘴有连续可行姿态但无法直连已知通道时，求解器依次试探直接抬升、向基座所在侧撤出后抬升、改变肘腕转动方向。侧移量沿横向为 40 至 150 mm，纵向和高度由局部采样确定，所有候选均受登记行程和关节范围约束。只在关胶阶段使用中间动作，保持原胶路的开胶点、方向和顺序。连接网络对可行的局部动作排序，完整往返通过后将成功样本写回。extension.json 中 lift_candidates 为可供连接的动作数，direct_lift 和 side_shift 标识成功方式。该机制不读取车型或胶路编号表。

本版排程时先以 25 ms 步长筛选机对。通过后再对完整时间表检查全部指令时刻及间隔不超过 5 ms 的采样点。启动时差方案也执行 5 ms 复核。未取得完整可行时间表时，不能由单臂通过数量推断协同覆盖。

## 保留原访问顺序的等待优化

要求多台机器人同时开胶时，原访问顺序始终进入候选池。若它在预测排序中落选，则保留一个复核位置，尝试只调整关胶等待。以原排程的末机回位时刻为时间上界，计算可用等待步数前将上界移动到相邻的较大浮点数，避免恰好整步的余量被舍去。最终仍以实际周期和同时开胶时长比较两份合格方案。

在 Hercules 3.2 m 分阶段研究批次上，8 组顺序候选与 48 组候选得到相同的完整时间表。164 条任务和原执行臂归属保持不变。整车周期 225.915 s，四机共同开胶由 0 增至 1.688 s。复核间隔至多 5 ms，六对机械臂最小观测净距 11.623 mm。这是固定路线的调时对照，独立求解的结果由各次运行的 summary.json 给出。
