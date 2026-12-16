# 入口恢复研究代码

交付与长期测试使用根目录的版本说明。以下改动用于独立开发环境，均以同一版已解压的源代码为起点。不要将两种研究条件的结果目录混用。

1. 将 [dev45 源码](../glueplan_sdk-0.1.13.dev45-source.zip) 展开到新的空目录。下载本目录内的两个补丁，放在该源码目录的上一级。在源码目录中应用第一项可复现 dev47 的实现。若需试验新增入口受阻后的局部调整，再依次应用第二项。
2. 在新的 Python 3.12 环境安装，记录求解器摘要。第二项属于源码实验，基础版本号与 dev47 相同，摘要会改变。禁止用改动后的求解器续算旧环境的结果。
3. 按根目录的 [接入说明](../ENGINEER_HANDOFF.md) 使用已登记工站，传入车身中面并从新目录运行。首次解包与后续续算分开。不得导入其他试验的路径。

```powershell
git -c core.autocrlf=false apply --check ../dev47-corridor-transfer.patch
git -c core.autocrlf=false apply ../dev47-corridor-transfer.patch
git -c core.autocrlf=false apply --check ../extension-repair.patch
git -c core.autocrlf=false apply ../extension-repair.patch
python -m pip install ".[geometry,solver,export]"
python -c "import glueplan; from glueplan.api import solver_fingerprint; print(glueplan.__version__, solver_fingerprint())"
```

## 差异与复现范围

第一项从同次求解的对侧运动中提取进退场参考，按目标工艺曲线调整连杆与喷口。第二项处理已接入胶路周围的新候选。若关胶直线连接受阻，先完成当前直接尝试和终点重试，随后对未排入的任务按执行臂和喷口分组，用时间下界最小的候选进行小步接近。一次失败只排除该尝试。已接入动作、待试候选和遍历位置随同一次检查点保存。动作仍需通过沿胶、往返连接和多机时序复核。

在第一项和第二项均应用的源码上，本地运行测试 1,424 项、训练测试 43 项通过。包含直连失败后调整冗余轴及中断续算。第二项尚未完成独立整车求解。研究记录中的同批分支去重实验另行实施，这两个补丁均不读取外部已排方案。工程师主分支未更换。

## 本次测试的求解器摘要

- 应用第一项后为 `16f161ea5a0ddb5da78257fc9ceafe905598480bcec27206688b16022fc7762c`
- 顺序应用两项后为 `3cfb03f74a6e8550158ad6074e3260cc2619dadee36a780d9243797bd605c1dc`

## 固定工站输入的入口对照试验

[entry_recovery.py](entry_recovery.py) 用于在已安装上述开发版的 Python 环境内比较两类入口。代码与 [test_entry_recovery.py](test_entry_recovery.py) 一起放在同一目录。运行 `python -B -m unittest test_entry_recovery` 可检查候选更新、关胶限制和进度搜索。实验入口独立于已交付的 wheel，未修改默认求解策略。

- `entry_waves(current, curves, arms, allowed, speeds)` 逐次返回胶路编号、原关胶姿态与候选。current() 读取本次求解的 paths 和 pending。curves 是原始世界坐标折线，单位为米。arms 以执行臂和喷口组合为键。allowed 由工站对侧策略、胶路与基座位置得到。speeds 按导轨和六个关节排列，单位为米每秒与弧度每秒。每轮合并原有与新增关胶姿态。候选来自同一次求解，不载入历史路线。
- `local_trip` 使用当前执行臂、喷口和原胶路。候选选择期间指令序号可能改变，因此重新按关胶姿态定位。若直接投影到远端受阻，则沿原曲线连续求解。clearance(q) 返回车身与自身的保守净距，单位为米。按求解器配置提供 clearance.upper_bound_m。duration(q0,q1,on) 应完成轨道、关节和工艺速度核对并返回秒数。
- `phase_trip` 接受已选执行臂与对应喷口的单条 process，包含 q7 和 source_u。调用前按 allowed 筛选执行臂。anchor 是当前关胶指令下标，knot 是沿胶指令下标。它分别调整导轨、肩肘和腕部的运动进度，延迟到候选通路形成后才检查中间位置，遇到干涉只移除该位置或过渡。progress_bridge 的输出只供提议，完整判定由 recover_trip 执行。
- 两个入口返回 static_pass 时仍须调用 `glueplan.fleet_repair.schedule_trip`，提供挂载完整工具的 pose、机间 distance、允许改变的等待和速度约束。只有返回 joint_verified 后才更新 current() 的 paths，并将对应任务从 pending 中移除。改变时间后用 `check_peers` 重新复核全部机对。未通过的候选不计作已接入。

首轮 166 个候选顺序由整理后的代码复现。分组进度试验对同一批 28 个组合做对照，候选初筛查询由 2,858 降至 2,546，新增的 2 个静态可行组合均对应同一条任务。包含后续完整复核与试排时，墙钟耗时由约 177 秒增至 260 秒。试验采用同一短行程输入的分支结果，尚未证明整车独立启动时能获得相同增益。仓库不含客户几何、工艺轨迹或运行日志。
