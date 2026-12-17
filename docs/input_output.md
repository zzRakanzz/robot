# 输入、生命周期和输出

### 四机时间表与执行顺序

在 `solve_fleet` 返回值或命令行的 `fleet_result` 中，读取 `scheduled_assignments` 展示联合核验后的实际执行顺序。每个机器人从 1 开始编号，字段与 `task_allocation.csv` 一致。开始与结束时刻对应开胶和关胶。Python 返回值中的 `allocation` 保留联合修复前的分配，修复可能改变执行臂、顺序和覆盖范围。

`execution_metrics.seconds_by_dispensing_count[k]` 是恰好 k 台同时开胶的累计秒数，含零台。数组各项之和等于整批时长。`simultaneous_all_s` 表示所有注册机器人同时开胶的时长。`robots` 按机器人编号列出累计导轨行程（米）、首末七轴位置（外轴米，关节弧度）、开胶、空程、等待和结束后停放时间（秒）。`finish_s` 为该臂末条指令时刻。

未形成时间表时这两项可能缺失或为空。部分通过时指标只覆盖已排入的胶路，剩余编号见 Python 的 `pending` 或命令行的 `pending_task_ids`。整车验收请检查 `all_active_complete`。

## 1. 工站包

交接范本同时包含桌面入口 `station_manifest.json` 和SDK入口 `station.json`，
两者共享同一workspace。`examples/prepare_station_inputs.py`为数据封装工具，
输入须先完成坐标、关节、工具注册并生成匹配的显示GLB；不自动从原始CAD标定。
PVC参考模型可选，工具语义完整的原始RAPID路径可单独作为工艺来源。

### 车身中面与跨侧搜索

在封装工站之前，将可选数值字段 `reflection_plane_y_m` 写入
`workspace/realistic_station_20261104/station_config.json`，再生成文件摘要。
该值是车身纵向中面在工站世界坐标系中的 Y 坐标，单位为米。只有中面平行于 XZ 平面时才可直接使用。
例如中面位于 Y = −146 mm 时，在已有 JSON 对象中加入 `"reflection_plane_y_m": -0.146`。
当前 Hercules 范本的中面为 0 m。不能用两侧基座的平均位置推定车身中面。

本地开发版的 `solve_fleet` 与 `refine_fleet` 自动读取该值。Python 显式参数
`reflection_plane_y_m` 或示例命令的 `--plane-y` 优先。未登记且未显式给定时，SDK 跳过镜像候选。
镜像仅提供搜索初值，目标胶路始终保留原始坐标与方向。修改中面、工站文件或算法版本后需要使用新的结果目录。
已发布的 dev14 请直接传入 `--plane-y`。

ZIP 根目录固定包含 `station.json`，所有引用为相对路径；禁止路径越界、重复
大小写文件名与符号链接。不会覆盖已有工站目录。RAR/7z 应先提取和规范化。
源 CAD 或 RobotStudio 原始压缩包仍需数据转换，不会把未知格式默认为可运行。

```json
{
  "schema": "glueplan_station/v1",
  "station_id": "vehicle_project_A",
  "backend": "abb_station",
  "units": {"length": "m", "angle": "rad", "time": "s"},
  "workspace_root": "workspace",
  "files": [
    {"path": "workspace/example.json", "sha256": "替换为实际文件摘要"}
  ]
}
```

`files` 是可选的整体资源校验清单。ABB 核心另会校验其内部输入清单和场景版本。
真实工作区应包含：

```text
workspace/
  abb_planner_release/backend/
    simulation_contract.json
    shared_rail_inputs/input_manifest.json
    shared_rail_inputs/execution_robots.json
    shared_rail_inputs/source_profile_json.json
    shared_rail_inputs/base_cad_manifest.json
    shared_rail_inputs/base_obj.obj
    scenario_inputs/ ...
    paper_algorithm_inputs/ ...       # 可选，只有匹配依赖的历史证据才复用
    shared_initial_evidence/ ...      # 可选，不匹配时重新查初态
    shared_verified_batches/ ...      # 可选，属于已验回放而非新计算
  realistic_station_20261104/
    source/source_station.json
    cad/joint_model.json
    cad/tool_mount.json
    cad/实际资产及各自清单
    station/scene_manifest.json
    station_config.json
```

这些名称是当前 ABB 数据适配器的接口，和车型名称无关。模型/车体/工具资源是
用户数据，不应复制执行脚本到工站压缩包。代码始终由 SDK 提供，禁止从导入包
执行 Python 文件。详细字段遵循产品原有输入契约：

| 对象 | 关键字段与含义 |
|---|---|
| 机器人实例 | 唯一 ID、基座 4×4 刚体变换、初始各轴值、轴方向、固定导轨区间、工具 |
| 机器人模型 | 有序关节轴、转轴中心、角限、额定速度、连杆实体及法兰定义 |
| 车身 | 车系原点、刚体资产、门状态、外形与空间单位 |
| 工具 | 实体安装变换、各喷口物理出口、喷射方向、TCP 外延；三者不得重复叠加 |
| 胶路 | 源开胶至关胶段、点序/方向、位置和姿态、源标识、工站类别 |
| 限制 | 警戒净距、位置/角度容差、速度、导轨断口、所有权和工艺可选策略 |

绝对关节角及导轨数值属于具体场景，不作为跨车型的学习规则。跨车型评估和
新机器人适配需独立数据验证，SDK 不内置另一车型的实验结果。

### 注册坐标与工站朝向

当前ABB适配器以车身坐标系作为规划世界系，`simulation_contract.json`中的
`workpiece_frame.world_from_workpiece`应为单位矩阵。车身实体、原始胶路、机器人
基座和显示模型必须已统一到该坐标系，单位为米。只改变显示模型的位置或朝向
不会完成输入注册。

若现场提供的是厂房坐标系W，以及车身在厂房中的变换`T_WC`，注册数据时使用
`p_C = inverse(T_WC) p_W`和`T_CB = inverse(T_WC) T_WB`统一位置及基座。
已经以车身坐标表示的RAPID目标不再转换；工具出口和喷射轴仍保留在工具局部
坐标中，各轴初始值和导轨编码器零点不因换参考系而改写。应保留`T_WC`作为现场
坐标映射资料，供控制器适配人员将规划结果转换回需要的坐标系。

当前ABB运动学使用沿规划X方向的直线外轴，轨向正负和各实例E1区间由输入登记。
换车型或工站朝向时，需要统一转换实体、任务与站位，并核对轨向仍符合这一模型；
不将任意方向的外轴当作X向导轨。机器人数量读取实例名册，轨道断口由各实例
所属区间限制。不同机器人结构使用相应的运动学和实体检查适配器，不通过改变
名称复用ABB连杆模型。

## 2. 调用生命周期

`import_station → validate → Planner.catalog → allocate → plan/verify → export`。

`allocate` 使用当前 `scenario_id`、`planning_profile_id`、约束和可达候选。
`plan` 必须引用对应 `run_id` 和 `assignment_id`；输入变化后旧分配不能执行。
进退场和共同时间尚未通过时，结果保持 pending，并保留已经通过的子段。
`verify` 和 `plan` 共用实际续算过程，不保证单次调用就覆盖全部任务。
`optimize` 以已有可行批次继续优化共同时间，不隐式重算所有沿胶。

可以传 `progress=callable` 接收真实阶段信息。请将完整返回 JSON 持久化，
不要只保存“通过数量”。一个会话内部顺序执行请求；每个工站独占结果目录。

### 已验批次续算所需的文件

续算与播放的资料范围不同。单个`paper_closed_loop/<run_id>`保存该批分配、指令和共同时间证据，但后续新求得的可达候选可能位于同一`results_dir`的`paper_mode_feedback/provider.json`。只复制批次子目录，会缺少这些候选；SDK会报告已分配模式证据不匹配，要求重新分配。

交接续算数据时，至少保留下列相互关联的资料：

| 位置 | 内容 |
|---|---|
| 导入工站`workspace` | 当前CAD、坐标、工具、胶路与约束；可选历史库在`backend/paper_algorithm_inputs` |
| `results_dir/paper_mode_feedback` | 当前用户求得的沿胶候选、入口恢复状态、相关生成记录与证据 |
| `results_dir/paper_closed_loop/<run_id>` | 分配、主计划、转场、完整指令、静态记录、共同时间与公开结果 |
| 批次内优化记录 | 实际时序反例、几何查询、已尝试分支及待继续的精确候选 |

当前车型的隔离复测曾因遗漏`provider.json`而缺少4个实际生成模式。补齐原文件并保留其输入绑定后继续，不修改胶路、关节指令或核验阈值。工程师应保留整个工站对应的结果目录；SDK代码包本身不携带私有车型候选库。

## 3. 实际 ABB 输出

真实 `paper_export` 输出保留产品的每机 CSV、合并 CSV、原始 JSONL/Parquet、
机器人信息及当前证据。字段包括时间、顺序、任务归属、7 轴指令、TCP、喷嘴、
空程/沿胶/等待、开关胶和优化事件。离散路径记录包括事件和阶段端点，
5 mm 空间采样不能替代控制器原生插补周期。

| 字段组 | 示例类型 |
|---|---|
| 身份 | string：scene/profile/assignment/plan/attempt/task/seam |
| 时间 | float，s；同一步事件用递增 sequence 区分 |
| 外轴 | float，m |
| 关节 | float[]，rad，按模型顺序 |
| TCP/出口 | float[3]，m，明确 world/workpiece 参考系 |
| 运动状态 | enum：空程、沿胶、等待、退出等 |
| 工艺状态 | bool：planned/simulated gun 与有效加工分开 |
| 事件 | AIR_MOVE、DISPENSE_ON/START/END/OFF、WAIT、CONTACT、优化、完成 |
| 净距 | float，m，注明场景与采样口径 |

`reachable_modes` 是较低层接口，输出原始输入轨迹和共同调度；其 CSV 只含
给定轴状态，不声称计算了缺失的 TCP 或喷距。需要完整真实车身导出时使用
`abb_station`。Python 结果为普通字典，可直接 JSON 保存或经调用方映射 DTO。

## 4. 控制器适配输出建议

以独立模块把通用轨迹转换为 RAPID/EGM：显式传入模型关节映射、控制器零位、
法兰/TCP 标定、工件坐标、外轴校准、加速度限制、IO 通道和命令应答协议。
保留算法原始输出、映射版本和控制器执行记录三份证据，现场回读覆盖实际执行
状态，禁止将计划开胶直接描述为真实 IO 已观察。


## 5. 0.1.1 的候选版本与重验规则

候选后端的 input_sha256 同时绑定 station.json 和 problem.json 实际字节。任何一份改变都需要重新导入与分配；旧会话也会拒绝已改变的输入。真实 ABB 后端仍使用原有分层场景/资产/轨道/任务绑定。

每次候选几何重验从 accepted=false、joint_verified=false 开始，并清除旧验证证据。失败、缺少回调或回调异常都不能继承上次的通过状态。回调异常抛出 GeometryCallbackError，其 partial_result 明确标为未通过。只有本次全量采样检查完成才恢复通过标志。
