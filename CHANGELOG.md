# 0.1.13.dev58

可直接构建的 Windows 训练 SDK。受阻恢复加入喷嘴逆向求解、抬升与侧向撤出。时序优化保留原顺序下的等待调整，最终机对复核间隔至多 5 ms。源码已合并基础实现与恢复补丁。

# GluePlan SDK 变更记录

## 0.1.13.dev45（本地研究候选）

- 在共同时间优化中加入成对关胶等待调整。利用交会时刻反馈排除冲突时差，按需调用时序模型为候选排序。
- 新增 `Planner.retime_fleet`。读取与工站对应的已验导出目录，直接输出独立的时间表、分配表和路径事件。示例统一采用该接口。
- 导出来源记录中加入场景标识、规划参数标识和实际请求集合，用于再调时和结果追溯。

## 0.1.13.dev44（本地研究候选）

- 对侧机械臂完成作业后的关胶退出轨迹可生成入窗候选。按本臂导轨零点和行程换算，局部调整受阻姿态。原胶路和工艺顺序保持不变。
- 每次成功插入后，后续胶路可优先尝试从新增的关胶位置接入。入口、加工、返回及同一时间表中的多机净距仍须通过核验。
- 时序网络按工站初始位和实际导轨方向计算输入，避免单独截取一段运动改变评分。沿用原模型参数。

## 0.1.13.dev43（本地研究源码）

- 从完整胶路和登记基座确定允许执行臂。恢复、断点续算、转移与最终开胶归属共用同一规则。
- 分步分配按每台机械臂的导轨方向和登记中面估计轨位与成本。
- 增加执行臂归属统计、违规断点与混合导轨回归测试。

## 0.1.13.dev42（本地研究源码）

- 修正车身和折臂搜索已扣除的检查次数在对侧接入阶段被重复扣除的问题。对侧起点筛选与延伸共用剩余次数的一半。

- 沿胶第一点受阻时，保留同一机械臂和喷口在不同起算点的候选，延后尝试同点的其他姿态。优先测试首个分支的 24 个扩大动作，再按网络得分交错查询未完成的分支。
- 独立保留不同起始姿态的沿胶证据。分支已被其他方案替代时记录 superseded 与实际检查量。续算复用调姿得分，实测工作量和拒绝原因分别记录。
- 同一胶路各备选姿态独立记录，已接入任务退出邻接组合。断点恢复保留未试的接入路径。
- 不改变公开的 Planner 调用、工艺顺序、几何验收及多机复核条件。

## 0.1.13.dev41（本地研究源码）

- 分配层和几何层共用穿窗连接的连续进度判断，减少路径仍在推进时提前触发的整批修复。
- 新增 fleet_passage_progress 事件，报告已验段数、总段数和续查轮次。暂停与恢复仍受原检查点及累计预算约束。
- 对照实验保留原工站输入与几何阈值，覆盖增长、停滞、路径切换、预算耗尽及中断后恢复。

## 0.1.13.dev40

- 多臂共同选择任务组访问次序和启动时差。为各臂单独调整次序的方案预留比较机会，保留原沿胶方向与关胶连接的速度检查。
- 使用时序网络比较同周期候选的共同开胶增益。按具体机对、两臂次序和相对时差排除失败组合。候选用尽时将这些限制带回时差搜索。
- 增加单臂候选保留、负时差、反向机对、碰撞反馈与双臂共同换序测试。

## 0.1.13.dev39（本地研究源码）

- 新增受阻首点的神经网络排序。输入由当前车身、机器人的相对运动和局部调姿先验生成。
- 保持小幅姿态搜索顺序与原始几何验收条件，扩大搜索时保留候选全集。增加 field_ranked_searches 统计和 10 项测试。
- 增加训练入口 training/train_expansion.py，沿胶轨迹和四机周期单独验证。未发布新安装包。

## 0.1.13.dev38（独立验证候选）

- 增加末机任务移交和全体机械臂启动时差联合求解，允许前部机械臂接手同站位侧、跨纵向区域的整条胶路。
- 新增从中段恢复接手路线的喷口选择顺序。复用换序阶段的共同时间筛选和六对复核，保留原始任务的加工时长下限。
- 对外记录移交前后的执行臂和整批时间差，保留移交前换序记录。新增九项测试。

## 0.1.13.dev37（本地源码，待独立求解）

- 任务组换序后重新比较不同关胶停留区间的提前与延后方案，保留最终六对复核通过且节拍和同步时间不变差的计划。
- 依据已发生的交会冲突，用时序模型调整同臂、同节拍收益候选的顺序。跨区间优先级也可独立使用。
- 采用部件包围范围加速相对启停时间筛选，计入启动前和完工后的停留姿态。
- 同时记录换序与调时的时间、采用的时移和最终开工时刻。新增六项回归测试。工程师初测包保持原版本。

## 0.1.13.dev36（独立验证候选）

- 全批共同时间核验后尝试闭合任务组换序。保留组内有向点胶动作和各臂行程，根据相对启动时差重新安排并行作业。
- 关胶连接反向使用前检查速度。共同时间复核通过后，输出换序与起步等待的明细。
- 受阻接入时仅为同一交会内存在并列的候选计算时序评分。


- 将已训练的人工调姿倾向用于受阻位置的局部方向排序，沿整段前后追踪。保留多分支解，并在重复检查前按整段轴位去重。
- 由同一机械臂或不同机械臂提出的已连接入口，按预计周期增量、完整往返时间及关胶用时排序。记录排序和最终恢复方式。
- 多次抵达同一入口时逐次比较相邻自由等待。远处的等候不直接抵扣当前插入的代价。
- 包含多臂共同提前与接近干涉区域的等待调整。沿用工站文件格式，未引入车型标识、胶路编号或指定喷口对应表。

### 多臂起始等待联合调整

- 在空程缩短后、近接调整前增加共同提前启动，保留组内运动时序及各臂七轴路径。排程摘要记录 `shared_release`。
- 增加共同开胶区间、互相阻塞、无收益回退等测试。五份既有时间表的对照与从零求解分开统计。

## 0.1.13.dev33（本地研究候选）

- 按最新时间表调整各臂的空程连接。任务顺序与胶路轨迹保持不变，整批复核后更新回位与开关胶时刻。
- 新增停留位置网络的离线训练和跨区域测试。生产调度未使用这项离线研究结果。
- 单车型复用路线实验中，整车完工时间从 237.13 秒降至 223.98 秒。该结果不属于空目录验收。

## 0.1.13.dev32（未发布）

- 根据滑座与接手臂轨道的距离选择末段任务，用接手臂自身姿态重新规划整条胶路。利用已有可调整等待时间消化新任务。
- 干涉发生在其他机器人等待期间时，调整其关胶停留位置，保留后续工艺时刻。分组调整后复核所有机对。
- 增加等待区间、双向进退出口、工艺停留、对侧限制、复核回退测试。

## 0.1.13.dev31（未发布）

- 在时间预约后加入跨臂时序约束求解，保留既有四机共涂区间。按两机冲突时刻反推可压缩的时间差，用时序模型给修复方案评分。
- 增加逐轮修复记录与测试。两组既有轨迹已完成排程复核，本版本的整站独立求解仍待完成。

## 0.1.13.dev30（未发布）

- 整车排程增加等待区间重分配，保留全部关节位置与开胶时长。使用时序风险对同收益方案排序，最终按指令节点和不超过5 ms的间隔复核全部机对。

- 增加由当前工站转肩动作生成进场候选的搜索分支，计入原几何查询预算。搜索缓存绑定新分支源码。

## 0.1.13.dev29（未发布）

- 首次排程与后续调时统一使用5 ms空程调整下限。新增受限速度、喷口时刻和开胶时长测试。

- 启动时序搜索按分支传递两机启动时间差，提前排除矛盾的时序循环。
- 新增约束传递、与穷举对照、四机争用同一时段的测试。保留全机对几何复核。

## 0.1.13.dev28（未发布）

- 共用转场的内部受阻点允许按净距修复，同一执行臂可参考反向运动已通过的位置。各次转场按自身喷口与时序独立复核。

- 在整批调时后收缩所有臂的关胶折返，保持六个关节和全部指令时刻，复核修改段及整批时间表。
- 增加双向导轨、同段两次折返、喷口切换、静止等待、段内干涉与失败回退测试。

## 0.1.13.dev27（未发布）

- 可选在线排序 v2 按整段胶路相对既有连通区域的最近和最远距离预测首次连通。保留原有区域探索次序、核验预算和导轨约束。
- 修正关胶位姿沿轨平移后在端点产生的舍入偏差。增加正、反向端点与非法输入的回归测试。
- 增加独立的首次沿胶受阻对照实验，支持空间隔离、辅助任务消融和标签打乱。实验不改变运行时的搜索优先级。

## 0.1.13.dev26（本地验收候选）

- 缩短末机的关胶转场，按每次替换后的实际回位时间更新末机。整批复核后再接受缩短的时间表。

## 0.1.13.dev25（本地研究版）

- 恢复受阻点时同步读取上次保留的七轴位置、局部调整半径和已用次数。相同目标沿用原预算，变更目标后重新检查。
- 增加 6 项恢复测试，覆盖预算耗尽、搜索暂停、目标变化、零步长停滞和不一致记录。

## 0.1.13.dev24（本地验收）

- 重新分配起步等待。通过开胶时段交集筛选启动时刻，在冲突前的关胶路径中安排等待，复核完整时间表。
- 新增 release_window 记录与 6 项回归测试。已验路线的局部复算与整车空目录求解分开记录。

## 0.1.13.dev23（本地研究版）

- 支持相同七轴位置的多次关胶到访。对普通接手失败的胶路，联合搜索折返连接、插入点和等待时刻，按实际机器人数量分配尝试次数。
- 沿胶轨迹细分时保留工站给出的净距上界，减少对无法改善当前姿态评分的候选查询。

- 在末机结束涂胶后，联合求解关节与滑座回位，重新检查所有机械臂对。

- 接手胶路时联合调整前后自由等待，保留整段胶路和已取得的多机共同开胶时间。
- 结合冲突时刻与时序网络评分搜索提前出发的机会，记录等待变化，复核完整共同时间表。

## 0.1.13.dev22（本地候选）

- 工站规划与整批复算共用调时入口。允许在相同待机位交换完整任务组，逐臂压缩空程后重新预约启动时差。
- 修复进场记录缺失沿胶引用时的续算错误。首次连通在线排序由 --online-connection-rank 显式启用。

## 0.1.13.dev21（本地调时研究版）

- 固定七轴位置、喷口和开胶时长，在各臂可用余量内用动态规划调整开胶时刻。候选通过整批机间净距检查后才接受。
- 将开场等待与首次共同开胶前可缩短的空程合并计算，保持各臂后续相对时序。原 315.47 秒时间表经过两步调时得到 292.31 秒。两者来自同一批已验路线，未将此结果计为新版本从零求解。

## 0.1.13.dev20（研究候选版）

- 修复接触修正耗尽单轮预算后，续算依赖新观测而触发缺失字段异常的问题。保留原点位、姿态、场景和搜索进度，续算后仍执行几何核验。

## 0.1.13.dev19（本地研究候选版）

- 按不同执行臂的数量确定难点恢复顺序，避免同一机械臂的多个姿态被视为多个执行选择。
- 导轨端点附近采用剩余关节行程估计可补偿距离，保留原有限位和整段核验。
- 末尾任务组提前后重算启动时间。全机共同开胶结束后按逐段速度约束压缩空程，冲突时恢复受影响的预约时段。

## 0.1.13.dev18（本地研究候选版）

- 允许在首点无解时扩大姿态范围。调腕学习只对已有连续运动的受阻点参与排序。导出记录分别统计网络建议、搜索顺序变化和实际命中。
- 桥接搜索报告当前查询量和组预算。连接候选仍须通过进退场与时间表复核。
- 以相邻胶路之间的空程余量调整共同加工窗口，支持没有共同开胶区间时生成第一个窗口。末机返回途中分段核验速度，复核所有机械臂组合。

- 对本次求解中因预算中断、连续参数跨度至少达到三分之二的沿胶片段，按起点、终点覆盖情况分组，各保留最长片段。优先补齐缺失端点较少的片段，再按原始方向加密核验整条胶路。片段及其延伸不能直接计入已排程任务。

- 按每轮求解结束时的几何记录输出沿胶缺口和进退场缺口。只剩单类缺口时允许在停滞后提前转入联合修复，保留尚未尝试任务的优先权。

- 同机不同喷口按各自的末端运动模型搜索连接。新胶路加入后，使用该臂剩余查询预算从更新的关胶轨迹搜索下一条连接，清除失去起始姿态的连接候选。

- 将固定关节姿态下的导轨滑移检查扩展到普通收臂退出。先检查滑移中点及四分点，发现干涉即换候选。通过预筛后仍执行完整逐段核验。

- 对最后完工机械臂单独优化末次关胶后的返程速度，保留路径及加工时刻。全组净距复核通过且节拍缩短才采用，随后再优化等待。对已排好 164 条胶路的研究时间表，返程优化与等待调整将 360.515 秒缩短至 343.911 秒。该结果仅评价排程阶段。

- 将空目录求解入口统一为 `Planner.solve_fleet()` 和 `--fleet`。省略轮数时按请求任务数计算累计上限，在预算内自动继续联合修复，默认关闭相对轨迹形状提示。
- 以相对启动时刻去除重复等待，按整批工时限制进退场排程。长时间表按列分块复用姿态计算。
- 末机归位允许从原运动段内部转向待机点。沿原插值保留前段，对新边检查速度、车身与自身净距，并复核全部机械臂对。
- 联合复核的缺口按任务回传到沿胶与进退场搜索，优先队列支持中断续算。通过整批复核的部分时间表按覆盖数保留，同任务集优先缩短完工时间。
- 提供提前加工整条胶路的内部函数。自动选择提前加工对象与等待位置仍在研究中。

- 共同开胶候选通过几何检查且重叠时长相同才计算风险评分。取消对未贯通胶路批量追加固定轨位初值的试验分支，保留已分配轨迹的基座间距诊断与轨位修正。

- 将本次求解中已接入的胶路作为下一阶段的逆解初值，避免反复求解同一目标。保存阶段开始时的胶路集合，恢复时保持投影顺序。
- 根据同向共线基座的实际几何、导轨方向与开胶行程识别无法通过延时解决的冲突。调整轨位后分别报告局部共同开胶和整批排程结果。

- 让每一轮新接入路线中的关胶姿态参与下一轮未接入胶路的候选生成。以实际轴位置重新定位入口，断点续算时保留波次、候选队列及端点重试顺序。每次接入均复核进出路径和共同时间表。
- 若某台机械臂在邻近搜索中没有候选，为其保留按喷口生成的远距离逆解初值。邻近排序阈值不再直接排除该机械臂。仍执行导轨端点限制、关节约束和完整几何检查。

## 0.1.13.dev17（固定整车试验源码，尚未打包）

- 入口直线接近受阻时，通过局部调整导轨及关节位置建立新的接近路径。先处理端点失败，再处理入口受阻，恢复时保持两组候选各自的顺序。每条候选仍需贯通关胶进场、连续涂胶和关胶退出并重新核验共同时间表。
- 连续小步采样时用连杆包围盒八角点的最大位移计算相对固定车身的距离下界。在下界不足或姿态跳变时对当前姿态执行原净距检查。输出 static_queries.separated_part_bounds 记录由下界排除的连杆查询数。
- 将直接求末端姿态受阻的候选留到第二轮，从已通过的入口沿胶路分步求解，重新检查进出路径和机间净距。记录候选顺序，恢复后保留尚未检查的入口。

- 使用本轮已核验的空程指令生成入口候选，按七轴位移与对应速度上限之比的最大值排序。先检查当前轨位和沿导轨平移后的逆解，再复核连续加工、关胶进退场与多机共同时间。仅找到入口候选不增加已完成数量。
- 新生成的沿胶轨迹与首次进退场搜索在同一次调用中完成，省去一次重复的沿胶核验。断点只保存沿胶候选，恢复后重新计算与最新时间表的连接。

## 0.1.13.dev16（研究分支已发布）

- 空闲机械臂接入使完工时间延长时，也比较在作业机械臂的插入路径。以联合复核结果决定归属。
- 在末机的关胶转场中搜索导轨折返，保留沿胶指令。直接提前引起干涉时尝试在关胶位置等待，按全体机械臂的共同时间复核。
- 联合修复完成后返回实际执行顺序、首末轴位置、导轨行程及各并发开胶数量的累计时间。详见 [输入输出说明](docs/input_output.md)。

- 沿胶候选按轮次交替搜索。首次找到沿胶轨迹时尝试短连接，接入失败的轨迹保留给后续搜索。
- 同一工站、算法及配置下，续算跳过已排除的候选。若候选内容或排序改变则重新核验该组。单次求解内以机械臂、喷口、七轴精确值为键缓存静态净距。
- 命令行新增 `trace_resumed`、`early_connection`、`early_rejected` 进度事件。接入失败只表示一次尝试未通过。已提交的任务由 `fleet_recovered` 报告，最终按 `fleet_result` 判断整批状态。
- 新增研究用双臂进度修正函数，可在插入等待之前筛选速度和静态净距。该试验功能尚未接入默认自动求解流程。

## 0.1.13.dev15（内部试验，未发布）

- 分别记录沿胶搜索、接入搜索与整批时间表的进度。同一求解任务可在中断后续算，增加预算时保留累计调用日志。
- 比较已参与加工的机械臂和空闲机械臂接入任务后的完工时间。预约前按原关节路径重算关胶时间，复核候选时间表的全部机械臂对。
- 轨位调整时保持喷射方向，并对两端关胶连接重新计时。局部共同开胶组合须通过进退场预约和共同时间复核，且不延长节拍，才替换原时间表。
- 根据静态净距评分上界减少候选查询，在密集区域复用车身几何模型。

## 0.1.13.dev14

- 在连杆自身间隙受限时改变肘腕高度差，保留原始胶路和喷距。允许从胶路末端关胶接入，到达起点后按原方向开胶。
- 首轮无完整进退场时，允许从已通过沿胶核验的姿态和登记待机位恢复。未分配任务的机械臂可以接入第一条胶路。插入后检查其他机械臂并按需重排启动时刻。
- 当完工时间与总启动延迟同时相等时调用时序网络排序，保留原有网络权重。
- 增加 fleet_recovered 进度和剩余任务列表。修正嵌套转场中任务完成事件早于本任务退出的问题。

## 0.1.13.dev13

- 从当前工站的导轨区间、机械臂尺寸和胶路位置推导深部逆解初值，保留原加工方向。加入肩肘限位释放、横向进入和受限部件反馈下的相邻轨位搜索。
- 延后反复未贯通的进退场请求，保留已验证前缀。修复短转向记录无法序列化的问题。
- 求解示例支持 --fleet 与 --tasks 联用，输出区分所选集合及全部活动任务。检查点仅限原版程序和同一输入使用。
- 增加独立入口评分评估工具。沿用现有网络权重。

## 0.1.13.dev12

- 增加 Planner.solve_fleet 及命令行 --fleet，按可达候选分配、沿胶与进退场反馈、共同时间复核的顺序连续求解。新增 resume 模式和 fleet_coverage 进度消息，区分已贯通与整批已核验。
- 加入车身开口搜索、受限导轨上的关胶转移、组内相对时序保留和末机等待压缩。时序网络参与候选排序，采用前仍须复核实际轨迹。
- 在固定 132 条胶路上复核等待压缩结果。独立空目录 164 条实验尚未结束。历史整车结果见 dev11，两个任务集的节拍不可直接比较。
- 优化逐点逆解中的导数及残差计算。包含训练代码、测试和示例，工站数据单独提供。

## 0.1.13.dev11

- 将转场能缩短的关胶等待与运动时间共同纳入排序。对仅缩短等待、仅调速和混合调整分别记录变更，均以共同时间核验决定是否采用。
- 同场景 164 条胶路的整批仿真用时从 398.588 秒降至 394.634 秒。四台同时开胶为 9.773 秒，导轨总行程为 109.740 米。增加调时动作排序与接触反馈训练入口，保留前三组模型权重。
- 新增 `examples/compare_schedules.py`。它按执行名册计算各并行层级的时长，列出同一任务集在两批之间的变化。

## 0.1.13.dev10

- 真实工站164条整批时间降至500.31199695659535秒，615060次采样机对检查通过；逐行核对公开SDK导出的109414条合并路径事件。
- 替代执行臂搜索在旧分配续算前获得独立机会；安全关胶路径前缀回写分配连接关系。
- 同预计节拍候选保留实际共同加工时间的比较机会；缺失模式在相同整批收益下优先比较登记导轨的几何距离。
- 指令时间改变后重新生成当前加工配对；保留原配对记录，场景和名册绑定继续生效。
- 重复共同时间压缩保留全部位置点，并为接近浮点时间分辨率的运动段保留正时长。实际编码后的完整时间表重新核验。
- 三个学习模型权重保持不变；四机同时开胶仍为1.7833867460932993秒，导轨移动量未改善。


- 使用当前机器人运动学、轴速和TCP速度限制，对整批既有空程进行时间重新参数化。保留原空间曲线、喷口事件和加工轨迹，逐臂服务候选；相同空间采样的车身/自碰记录可转用，机间时序重新核验。
- 已训练时序网络在初始释放候选进入几何检查前排序。164条完整路线由738.387930秒降至572.004045秒；相同输入对照中网络与数值排序得到相同572秒方案，网络减少4.78%新增机对查询和19.71%本次墙钟耗时。四机共同涂胶仍为1.783387秒。
- 将空程提速后实际失败的时序候选回写普通预约修复，保留原指令、实际冲突状态和共同加工目标。驻留、粗筛及完整机对检查中断后，可以继续精确候选，不重置分支计数。
- 优化搜索在执行模式、共同时间和空程三个方向轮转，等覆盖子分配继承已验末机时间上界。关胶绕行恢复使用原接触反馈内核与同一工具总成的喷口事件。
- 当前源码150项测试通过；公开Planner.plan和Planner.export复测164条同摘要时间表，四机独立CSV与84,413行合并路径事件通过结构、时序、七轴/TCP及开关胶完整性检查。未重新训练既有权重。
- 输入与交接说明补充完整续算目录：保留用户生成模式库及关联分配；公共SDK不包含私有车型CAD、源程序或完整实测路线。EXE与工程师基线不随开发SDK自动替换。

# 0.1.13.dev5

- 从真实机间冲突姿态出发，对对方的后续运动查找局部净距释放区间，生成短等待候选；不再只有整段运动结束这一释放时刻。探测记录与完整运动核验分别保存。
- 允许将目标加工前已有的关胶等待前移到受阻位置，保持初始启动、总等待量、目标加工时刻和后续指令时间不变。新增预约交换候选继续经过时序网络排序、驻留检查和完整共同时间核验。
- 追加局部释放、未知几何、不足等待额度及实际指令合成的回归测试；没有重新训练网络。实际工站节拍结果单独记录。
- 修复候选来源编号压过周期目标的排序：先比较各候选组的服务次数，再比较预计完工时间和学习风险，使后生成的短周期局部修复也能及时得到检查。


# 0.1.13.dev4：解除执行模式扩展对空程优化成功的依赖

- 在时序优化与执行模式优化交替运行时，每次进入执行模式阶段均服务当前缺失的执行臂候选；无需先获得空程捷径改善。
- 保留已有待续分配和连接的优先续算，以及已验整批时间表。新模式先生成沿胶和连接证据，再进入重新分配及共同时间核验。
- 回归测试经过实际优化分发函数，覆盖尚未尝试空程和空程尝试失败两种历史状态，检查模式策略网络入口与几何查询统计继续传递。

# 0.1.13.dev3：共同加工不足候选的局部预约修复

- 从实际连续加工事件和关胶路径节点生成局部加工窗口，保持早启动，只在选定胶路之前等待；将该等待对后续全部任务的时刻影响一并计算。
- 普通共同时间求解不再只丢弃共同开胶不足的短周期候选。有限的局部预约候选进入原几何检查，真实冲突随后进入已接入时序网络的修复队列。
- 候选由当前机器人数量、路线、关胶节点及完成时间上界计算，不写入固定车型、胶路编号或时刻；记录预测和实际共同开胶时长及几何结果。
- 0.1.13.dev2的真实调用为127个候选、3384次前向计算；整批仍为782.918124秒、四机共同开胶1.783387秒。本版收益需按新的实际计算结果报告。

# 0.1.13.dev2：学习排序前移至驻留几何筛查之前

- 先对数值可接受的共同时间修复候选进行网络排序，选中后才筛查原关胶节点的驻留占用；避免全部等待方案在排序前耗尽几何预算。
- 维持冲突双方和修复类别的探索公平性；完整时间表验收及查询预算中断仍由实际几何模块处理。
- 0.1.13.dev1真实普通SDK优化完成241个候选评分和5922个机对时间窗推理，但未改善782.918124秒整批基准。该结果与本次排序前移实验分别记录。

# 0.1.13.dev1：普通共同时间修复接入时序预约网络

- 修复网络仅接入专用预约反馈分支、普通共同时间修复候选仍按确定性规则排序的缺口。初次核验、普通续算、节拍优化和空程变更后的重排共用网络排序入口。
- 对同一完工时间的候选，用实际运动状态的历史时间窗和提前300毫秒的预测风险排序；保留修复类别探索、末机完工时间目标和完整几何验收。评分不代替碰撞判断。
- 每次排序记录父时间表摘要、实际冲突时刻、让行与预约机器人、候选控制摘要、时间窗、模型摘要和计算用时。缓存区分机器人角色和冲突时间，避免相同等待参数复用错误评分。
- 普通短轮次在数值初值之后保留实际修复展开名额；共用同一网络实例与计数，三网络汇总增加时序网络的实际前向次数，嵌套分支去重且不同请求不累计。启动初期历史不足时使用有效掩码。
- 空程优化可由真实时序冲突定位阻塞末机的较早完工机器人，不再仅选择关键机器人自身的导轨折返。候选需要重新静态核验和共同时间复核，并保留原四机共同涂胶时长下界。

- 从真实沿胶开关事件提取各机加工时间窗，联合提前或延后多台机器人的启动时刻，以末机完工时间优先、共同涂胶时长其次产生候选。
- 保留连续胶路、喷口、运动速度及已有空程等待位置；候选必须重新经过完整机间干涉检查，不继承原时间表的通过状态。
- 按不同启动相位保留候选，避免几何计算预算全部用于近似相同的早启动方案。两轮真实整批相位搜索均未产生更优合格时间表。已交付的0.1.12rc1安装包保持原样；本版真实SDK整批验证另记，不将新增排序功能等同于节拍提升。

# 0.1.12rc1

- 在当前算法后端复核164条、782.918124秒的完整方案，并保留1.783387秒四机共同开胶时段；781.888386秒但无四机共同开胶的候选单独记录。
- 工站整理工具同时输出桌面与SDK入口，两者共享同一组模型、坐标、胶路和约束。PVC参考模型改为可选，缺少工具语义且无法定位原始RAPID时明确报告输入缺项。

# 0.1.12.dev1

- 新分配使用同一工站、同一胶路集合的合格历史时间安排作为搜索初值。完整路径不变时复用对应等待；路径变化时仅在同一空程段中找到唯一相同轴位和喷口的位置才提出等待建议。
- 从历史时间表提取空程时，去除显式记录的启动和预约等待，保留实际运动时间和未标为等待的停留。
- 每个建议均重新进行共同时间干涉检查，不继承旧时间表的通过状态。0.1.11候选1000.2141秒未替代正式787.7355秒基准。

# 0.1.11.dev1（已验空程复用开发版）

- 修复新增执行候选后重新分配任务时，只复用包内原始时间表而遗漏本次运行已优化空程的问题。
- 从所有通过当前工站、任务和导轨绑定的已验批次提取关胶运动；相同时间表去重，保留喷口切换与加工边界。
- 将匹配工站的运行来源传递至静态核验，复用完全相同运动边的检查结果和已记录观测。
- 只复用实际运动边，重新分配不继承旧四机共同时间证明。增加短通路保留、无效批次过滤和边界分隔测试。
- 本版未更新网络权重。真实整批效果以本版运行记录为准。

# 0.1.10.dev1（时序网络开发版）

- 加入由原生几何反馈训练的轴间交叉注意力＋因果时序注意力网络，预测300毫秒后的干涉风险。
- 将网络接入正常预约反馈流程，对预计完工时间相同的关胶候选排序。原来的全名册几何接受条件保持。
- 网络接口支持不同轴数、不同机器人名称，站位与轨道区间取自输入；增加独立数值调用入口与训练脚本。
- 新模型在1001个分组测试样本中识别47/48个干涉样本；82项独立安装测试通过。
- 安装版已对真实164条胶路执行公开 optimize、verify、export；10份CSV的50列、时间顺序及164组开关胶与任务完成事件检查通过。整批仍为787.7355448870039秒，四机共同加工仍为1.7833867460932993秒。
- 真实普通预约阶段实际完成34个候选排序和918个机对时间窗计算。本轮没有合格的新整批时间表，不以局部预测实验代替节拍改善。
- 本版不以训练指标代替完整加工时间。正式SDK、EXE与既有通过时间表尚未替换。

# Changelog

## 0.1.9.dev1 — development

- Removed the same-sequence feasible-clock prerequisite from processing-window reservation feedback. New task orders may now enter the feedback loop during their first cooperative verification.
- A cold search receives an explicit completion bound, or the ordinary runtime derives a finite search horizon from actual complete-chain durations. An unfinished cold search returns no selected execution and no accepted pair schedule.
- Connected the ordinary continuation stage to this cold path while preserving the existing same-input incumbent behavior and saved observations.
- Task-order rotations and moving reservation detours are being evaluated separately; they are not advertised as installed, verified SDK allocation operators. No improved complete-station cycle or new neural training is claimed here.

## 0.1.8.dev1 — development

- Added processing-window checks before entry repair: own joint motion uses local time and every opposing robot uses the proposed absolute time.
- Added time-label search over retained gun-off path nodes, allowing extra waits to be split across safe actual nodes while preserving the original directed processing path.
- Connected the operator to reserved-progress scheduling and its ordinary hold, coarse and complete-roster checks. Completed observations are bound to the exact parent clock and retained across attempts.
- No new network training or improved real-station makespan is claimed for this revision. The production EXE and released 0.1.6rc1 remain unchanged pending qualification.

## 0.1.7.dev3 — development

- Add event-anchored interaction-priority exchange to ordinary optimization. Robot groups come from input rail regions; task identifiers and vehicle dimensions are not embedded in the proposal rule.
- Carry the selected processing tasks, tools, directed modes and local start times into reservation repair so that fixing an air-movement conflict does not silently remove the intended common processing interval.
- Require timing candidates to preserve the incumbent's all-active-robot processing overlap while reducing the completion time.
- Alternate current-clock optimization with execution-option and assignment work, so an unfinished reassignment does not consume every later optimization call.
- Fix the continuation action after conflict-feedback reassignment: a newly allocated child enters planning instead of trying to optimize a clock it does not yet have.
- 56 source and installed-wheel tests passed. Installed 0.1.7.dev3 completed the real 164-task optimize and verify calls, retaining the qualified 787.735545 s clock and 1.783387 s common processing interval. Specialized shorter timing candidates still failed the geometric gate. This development revision has not replaced the released 0.1.6rc1 SDK or the EXE.

## 0.1.6rc1

- Expand missing execution-arm options from measured completion slack and incoming air cost, before repeating timing on unchanged routes.
- Keep opposite-side ownership and each input rail domain; use the existing continuous-IK, physical-outlet and real-CAD generator for the selected alternative.
- Invoke the trained shared tool/direction model in ordinary optimize requests. Record actual forward calls separately from model configuration.
- Retain candidate attempts and geometric frontiers across optimize calls; a bounded unsuccessful search does not remove an executable task.
- Feed newly connected options to reachability-first allocation, then to complete common-clock verification. A qualified locally optimized parent remains usable for later reassignment.
- Merge new and retained timing proposals with their paired node waits and source records, after checking their command identity.
- Use a bounded 1.5-million-triangle/1024-model body cache to reduce repeated reconstruction. Cache models only; query exact source geometry at every checked pose.
- 52 installed-wheel tests passed, including preservation of a feasible local parent when a shorter successor is unverified. Real-scene SDK qualification is recorded separately in SDK_VALIDATION.json.

## 0.1.5rc1

- Integrate counterexample-driven air refinement into the ordinary Planner.optimize / native optimization action.
- Select paths from actual bottleneck completion times and rail reversal; preserve original processing geometry and gun-off hold locations.
- Use station CAD, robot model, registered rail intervals and station/call speed limits. Save actual counterexamples and partial geometry progress between calls.
- Run normal full static and all-robot-pair time verification before replacing the master paths, selected execution and export basis.
- Keep the complete incumbent if a path or time candidate fails; continue the existing timing and assignment feedback flow when air refinement does not improve it.
- 42 source regression tests. Installed wheel and real-geometry qualification are recorded separately in SDK_VALIDATION.json.


## 0.1.4rc1

- Add counterexample-driven air-path decomposition. Failed actual connections select retained safe waypoints; accepted chords enter a directed graph with original edges preserved.
- Prioritize rail reversals and time saving without task-specific poses or vehicle dimensions.
- Query the unchanged static sample grid in hierarchical order with reusable failure locations. Integrate the same implementation into native static and air-connection checks.
- Preserve gun-off hold anchors and provide remap_air_wait_nodes; a removed hold cannot silently move to another pose.
- Keep path proposals separate from complete common-clock acceptance. No new neural-network training in this revision.
- 38 clean-install regression tests. Real geometry and common-clock qualification are reported separately in SDK_VALIDATION.json.


## 0.1.3rc1

- Fix concurrent-processing target handoff: numeric candidates retain actual task, mode, port and process-local time through scheduling and reservation repair.
- Generate hint ownership in the closed-loop caller so repair receives the same candidates that were geometrically tested.
- Preserve the 164-route incumbent when a concurrent-processing repair remains in collision; no failed candidate inherits acceptance.
- Add a regression for processing targets under nonzero existing start delays (31 tests total).
- Installed 0.1.2rc1 public Planner.optimize completed the real 164-route case at 808.9001 s. The new handoff and its repair calls were also exercised on actual geometry; four-arm simultaneous processing is still unsolved.


## 0.1.2rc1

- Add geometry-matched numeric timing projection; changed or ambiguous air paths lose old waits.
- Use noncritical-chain slack to propose concurrent processing, retaining useful regional relative timings.
- Connect these candidates to the real `Planner.optimize` all-pair gate; accept an optional decoded `timing_reference` execution.
- Prefer actual phase-entry gun-off waits and phase-end releases for witnessed interference repair; keep the local-progress policy selectable.
- Actual 164-route timing projection passed 433,614 pair checks: 1067.9501 s to 808.9001 s. Four-arm processing remains a separate ongoing optimization target.
- Preserve all 0.1.1 artifacts. This is an algorithm release candidate; no controller program is included.

## 0.1.1

- Fix candidate re-verification carrying prior acceptance into a failed or pending result.
- Fail closed on geometry callback exceptions, exposing an explicitly unaccepted partial result.
- Bind candidate identity to both manifest and actual problem bytes; reject changed file/in-memory revisions.
- Add regression tests reproduced against published 0.1.0, preserving that original release.

## 0.1.0

- Add isolated real ABB planning backend and stable Python session API.
- Expose the existing reachability-first allocation algorithm on explicit input data.
- Add safe ZIP input, scene binding, progress/error handling and disk export.
- Include current trained priors and generic constraint/recovery-policy helpers.
- Add synthetic positive/negative controls and package-installation checks.
# 0.1.13.dev6（待真实工站续算）

- 专用共同加工窗口修复现在能够接收局部预约目标及其后续修复候选，不再仅接受原启动相位提示。
- 目标喷口、执行模式、加工时刻和任务名册仍按实际候选检查；同一候选目标的重试标识同时绑定目标加工时刻。
- 追加局部预约接续、改善后候选选择，以及执行模式变化和目标对齐丢失时的拒绝测试。当前为未发布候选版本。



## 0.1.13.dev7 — 风险引导的驻留检查（开发中）

- 保留时序网络逐机器人对、逐预测时刻的风险输出，按风险优先执行实体驻留检查。
- 预测检查未拒绝时保留所有普通采样；低风险预测不能消除真实碰撞。
- 三项新增测试覆盖早期拒绝、普通采样保留与未预测碰撞。工站提速效果待测量。


## 0.1.13.dev8 — 同步等待风险传播（开发中）

- 候选与父时间表比较，识别新增及改变的等待区间，对所有相关机器人对建立时序网络输入。
- 将同步等待风险传回候选排序与实际驻留优先检查，保持完整几何验收及原阈值。
- 去除重复的机器人对／预测时刻；既有训练权重不变。新增测试覆盖第三臂等待传播与不变等待的计算范围。
