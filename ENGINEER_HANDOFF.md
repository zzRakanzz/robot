# 工站自动训练与工程交接

适用范围为 Windows x64 开发版 1.3.18-dev.58 的工站学习入口和 GluePlan SDK 0.1.13.dev58。仓库位于 https://github.com/zzRakanzz/robot/tree/codex/neural-common-clock 。独立集成仅需安装 wheel 及其依赖，执行 run_station.py。源码构建使用 research/build_training.py 编译距离计算动态库，直接安装源码目录会缺少该库。

## 1　导入前的现场定义

以已经完成注册的 glueplan_station/v1 压缩包为输入。Hercules 范例的根目录有 station.json（格式、工站编号、后端、工作目录、单位与文件摘要）、station_manifest.json（车型、修订号、机器人与任务数量）、runtime_asset_references.json（展示资产与工作目录）、station.glb 和 workspace。原始 CAD 和 RAPID 需要在打包前登记到统一坐标下。工程师应提交车身、车门及其开闭状态，机器人及其运动范围、基座和待机位，喷口相对法兰的位置与方向，按实际开关胶区间组织的有向工艺点。

每台车的登记数据分别给出各滑座的理论零位、正方向、两个行程端点及基座到车身的横向距离。保留独立直线导轨的分段边界。导轨在工站中沿 X 方向布置，改变长度和安装距离后应重新生成工站及文件摘要。换型时同时切换渲染模型与计算数据。只替换展示模型会导致屏幕和求解场景不一致。

## 2　桌面与算法调用

桌面程序用独立进程执行训练；Python 公共接口是阻塞调用，应用端宜从后台任务调用。表中内部文件用于追踪实现，应用只需使用公开入口。桌面原有历史批次浏览和基准算法入口独立保留。

| 桌面操作 | SDK 或内部实现 | 读取和写入 | 工程师判读 |
| --- | --- | --- | --- |
| 导入工站、切换车型 | 桌面 station-library.cjs；SDK glueplan.import_station | 工站 ZIP → 工站对象与标识 | 目录读取成功只说明工站可载入 |
| 切换后自动训练 | 桌面 training-job.cjs → desktop_training.py；独立程序调用 glueplan.train_station | 工站、新作业目录 → summary.json | 桌面勾选自动训练；集成程序在导入事件中启动训练调用 |
| 独立求解 | glueplan.train_station(source, folder, cold=True) | 新目录，隔离共享模型 | 不读历史路线；不读取或更新共享模型库 |
| 继续训练并重算 | glueplan.train_station(source, folder, model_dir=library) | 同工站模型库、新目录 → training.json、weights.npz | 比较 previous 和 revision；每轮重新求解 |
| 恢复中断作业 | glueplan.train_station(source, folder, resume=True) | 原目录、原工站、原参数 | 如原任务指定 cold 或 model_dir，恢复时同时指定原设置 |
| 执行臂分配与路线恢复 | 训练流程内部 cold_station.py、end_recovery.py | rail_layout.json、progress.json、chain-*.json | static_pass 为单臂结果，不能代替多机时间表 |
| 多机排程与复核 | 训练流程内部 simultaneous.py | summary.json、clock.json | 同时检查 scheduled、pending、deferred、joint_verified |
| 查看开关胶与轴位姿 | 训练流程内部 cold_station.export | events.csv、clock.json | 按同一作业的时刻关联；保留单位和初始位姿 |
| 定位多机同步加工、拖动、复位 | 桌面 desktop_training.prepare 与播放器 | 从开关胶区间求交集 | 仅桌面展示；无需再次训练 |

## 3　模型保存与持续更新

首次调用时选用新的作业目录。默认模型库为作业目录的同级 station_models，程序在工站摘要子目录下保存 weights.npz。再次求解同一工站时更换作业目录，保持模型库不变。一个工站同一时间只启动一个写入任务。每轮结束后进程退出，下一轮由重新导入或显式调用触发。单独的 import_station 调用不触发训练。

training.json 的 previous 表示启动时读入的版本，revision 表示当前版本，observations 表示本轮采集量。分配、关键位置恢复和时序网络分别更新。缺少正负样本时可保留原版本。十条胶路联调首轮用时约 840 秒，三个网络分别采集 20、25、805 个样本，版本从 0、0、0 更新至 1、2、3。第二轮新作业启动时已读回 1、2、3。该实验检验权重传递。比较训练收益时还需固定任务集合及计算预算。

## 4　如何读取计算结果

先查看 summary.json 中 active、deferred 和 pending，再读取 scheduled 与 joint_verified。个别路径通过单臂检查后仍需处理同时占用车窗、共享车内空间与转场冲突。clock.json 中各臂的 time_s 使用秒，q7 中导轨使用米，转轴使用弧度。events.csv 的位置和外轴使用毫米，角度使用度。按时间与胶路编号关联开胶、关胶和转场。若中断时只有 progress.json 和阶段记录，应按原配置恢复。工程师应保留整份作业目录。

桌面内置 164 条时间表来自分阶段恢复与统一调时，末机回位 225.915 秒，其中四台同时开胶累计 1.688 秒。该批次的 review5ms.json 是附加复核记录。新工站独立求解以自身输出为准。当前数据供离线联调，控制器认证和第二车型试验待补充。
