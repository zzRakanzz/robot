# 工程师接入与版本选择

## 首次联调

1. 保留当前工程师联调环境，另建 Python 环境安装本开发包。以 [README](README.md) 中的版本核对命令确认宿主应用调用的实际路径。
2. 在模型准备阶段录入工件坐标、基座、六关节轴向与零位、外轴端点、停车姿态及喷口。导入时提交已登记工站。新车型使用独立目录。每臂仅在各自区间内滑动，能否承担对侧前后区胶路由完整路线决定。
3. 先执行空目录求解，观察最后一行的已请求数量、共同复核结果与待解任务。若用显式子集测试，完成该子集只代表子集通过。
4. 对已导出的时间表选择是否进一步调时。开发版输入从 `Planner.export` 产生，无需制作独立 ZIP。软件默认保留原时间表。切换车型、导轨或喷口后使用新的求解会话。

## Python 接入

```python
from glueplan import Planner, import_station

station = import_station("station.zip", extract_to="work/input")
with Planner(station, results_dir="work/results") as planner:
    batch = planner.solve_fleet(
        use_motion_shapes=False, settings={"online_connection_rank": True},
        continue_on_plateau=True, reflection_plane_y_m=0.0, progress=print)
    if batch["joint_verified"] and batch["verified_count"] == len(batch["allocation"]["requested_task_ids"]):
        planner.export(batch, destination="work/output")
        paired = planner.retime_fleet("work/output", destination="work/paired",
                                     max_trials=48, progress=print)
        print(paired["execution_metrics"])
    else:
        print(batch["status"], batch.get("pending"))
```

原生工站包、输出目录和工作缓存应分别存放。调时可在独立的新会话运行，只需重新加载相同工站并指定原生导出。每次写入新的空目录。

## 中断后续算

以上 Python 示例使用 Y = 0 m 的工站中面。更换车身后从登记的位姿确定该值。首次调用须使用空的解包、结果和导出目录。首次命令见 [快速开始](README.md#快速开始)。中断后，若 `work/results/fleet_checkpoint.json` 已生成，保留目录和安装版本，直接读取解包后的输入。

```powershell
python examples/solve_station.py work/input work/results --fleet --online-connection-rank --continue-on-plateau --plane-y 0 --resume --export work/output
```

将 ZIP 再次解压到已填写的输入目录会触发目录非空错误。若导出目录已有文件，给 `--export` 指定新的空目录。同一轮续算需要保持工站、任务范围、模型选择和预算语义一致。更换车型、导轨区间、安装位姿或喷口后，从独立目录重新开始。

## 宿主软件如何显示进度

| 回调或返回值 | 界面含义 |
|---|---|
| 导入成功 | 已解包并读入工站信息，尚无完成轨迹 |
| `fleet_coverage` | 已接通的单机路线数，保留调用次数 |
| `fleet_recovered` | 显示 `pending_task_ids` 和本次接入清单 `recovered_task_ids`，用完成数更新界面 |
| `fleet_result` | 示例程序最后一条汇总，用 `verified`、`requested`、`joint_verified` 和 `all_active_complete` 决定整车状态 |
| `Planner.solve_fleet` 的 Python 返回值 | Python 读取 `verified_count`、`allocation.requested_task_ids` 和 `joint_verified`，显式选择的子集应单列 |

例如本轮主循环的 159 表示首轮接通数，最后的 164 才是已通过共同时间表检查的数量。若规划尚未结束，导出目录可能为空。宿主应持续读取标准输出，异步更新界面。详见 [接口清单](SDK_REFERENCE_INDEX.md) 及 [研究交接指南](research_handoff.md)。

## 研究补丁的使用

dev50 仅供隔离研究环境使用。解压本页 dev45 源码包到空目录，将 [补丁](research/dev50-recovery.patch) 放在该目录的上一级。在包含 pyproject.toml 的目录中执行以下命令。补丁已经包含转向复用、对侧入口迁移和余下胶路的恢复改动，只应用一次。

```powershell
git -c core.autocrlf=false apply --check ../dev50-recovery.patch
git -c core.autocrlf=false apply ../dev50-recovery.patch
python -m pip install ".[geometry,solver,export]"
python -c "import glueplan; print(glueplan.__version__, glueplan.__file__)"
```

确认版本为 0.1.13.dev50 后，按[开发版复测方法](research/README.md)在新的结果目录中启动求解。应用本补丁的版本已将空间入口、等效腕姿和多机调时接入 `--fleet`。无需再导入单独的研究脚本。工程师手中已有的安装包仍按各自版本运行。

直接接入 Python 时，在进度回调的 `attempt.stage` 字段收到 `wrist_probe` 时可提示“尝试关胶入口”。收到 `stroke_static_pass` 表示机器人单独运动时通过了检查。若出现 `clock_unresolved`，该任务尚未排入共同时间表。命令行示例只显示部分进度字段，批次完成情况读取最终的 `fleet_result`。使用新的结果目录前先保留旧版本的输出，便于比较相同任务集合下的周期和净距。

开发版在 `Planner.solve_fleet` 和 `Planner.retime_fleet` 内增加了干涉区让行次序的求解。调用方式不变。若已有共同开胶区间，保留它。若没有，且末机在待机位有可调整的等待，程序将尝试把等待放到关胶节点。采用新时间表后，用最新导出中的时间和事件更新界面，勿沿用旧的开关胶时刻。离线设计的额外退让路径只做对照，不随本次算法自动执行。
