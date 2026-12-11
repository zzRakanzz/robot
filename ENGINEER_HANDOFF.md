# SDK 0.1.13.dev10 技术交接

## 1. 交付边界与安装

本开发版用于算法初步测试，不替换工程师现用0.1.12rc1及EXE 1.3.9。同一Python环境只安装一版。下载wheel后运行 `python -m pip install ./glueplan_sdk-0.1.13.dev10-py3-none-any.whl`；源码压缩包包含测试和训练入口。依赖与配置见[README](README.md)。

真实CAD计算使用NumPy、SciPy和python-fcl及其原生依赖，Parquet导出使用PyArrow。算法包不携带第三方二进制库。已部署的合格依赖目录可显式通过 `Planner(..., dependency_paths=[...])` 提供。

## 2. 工站输入与注册

工站ZIP以 `station.json` 为入口，附规范化workspace、机器人与车身模型、场景站位、初始各轴值、导轨方向和端点、工具喷口、连续胶路及约束。统一使用米、弧度、秒；胶路和工具的坐标系必须与场景注册一致。注册在工站输入准备阶段完成，不由物理引擎猜测。具体字段、目录和准备脚本见[input_output.md](input_output.md)及源码examples/prepare_station_inputs.py。

`import_station("station.zip", extract_to="workcells/car_A")` 将工站解压至调用方指定的新目录；`Planner(station, results_dir="results/car_A")` 使用独立、固定的结果目录。导入只检查结构与声明摘要，不代表胶路几何已经通过。不要把Temp目录当作必须使用的路径。

每台机器人输入其对应轨段、实际零点、行程端点和初始轴值。同侧断开的轨段分别登记，不能跨越断口。更改车型、站位、轨道、喷口或胶路后重新导入并生成对应结果，不复用旧场景的通过标签。

## 3. 调用与恢复

调用顺序为 `catalog → allocate → plan/verify → optimize → export`。分配依据已验可达模式及连接代价；缺失模式进入路线生成，整段进场、加工、退出和共同时间核验通过后才计入执行覆盖。一个Planner绑定一个工站，切换车型创建新会话及独立results_dir。

长计算保存返回的run_id、assignment_id、settings及整个结果目录。恢复时以同一输入和结果目录创建Planner，继续传入真实返回结果调用，不手改内部搜索阶段。保留paper_mode_feedback/provider.json、paper_closed_loop及其相关子分配、静态依赖和时间映射；只复制一个批次文件夹可能遗漏后续模式或关联证据。

`plan` 与 `verify` 共用分层生成和核验，verify是实际续算。`optimize` 在共同时间修复、关胶路线改善与替代执行臂候选扩展间推进。预算用尽可保存待续状态；只有accepted=true且joint_verified=true的完整方案进入执行导出。失败候选保留原因，不覆盖原已验方案。

## 4. 学习模型与通用性

三组离线训练网络分别学习人工喷口/相对方向选择、接触约束下的恢复动作排序、基于既有机器人运动历史的时序预约风险。运行时冻结权重，实际几何检查决定方案是否通过。源码training目录提供训练入口；数据按归一化局部几何和运动状态表示，不以胶路编号指定绝对关节或外轴答案。

当前真实CAD适配器已在ABB IRB4400＋E1和Hercules车型上计算；通用reachable_modes接口允许不同机器人数量和轴数，但调用方必须提供实际路线、连接及static_checker/pair_checker。另一机器人类型需要相应运动学与几何适配器；跨车型实证由后续数据补充。

## 5. 死解、恢复与人工介入

默认喷口或局部路径无法继续的任务作为受阻问题，记录受阻阶段、接触对象、已搜索执行臂、喷口、方向及窗口等。算法可改变喷口和相对接近方向、沿胶姿态、导轨位置、执行臂或进退场连接；仅时序冲突则修复释放和等待。学习排序指导这些动作，不能直接写入通过结论。

有限候选或本次计算预算用尽不等于数学上绝对不可达。未形成完整通路时输出待续/暂缓及失败记录，由工程师据现场信息补充约束或调整输入。本次164条在当前登记约束下已有完整已验路线；这不免除新工站的求解。

## 6. 输出、时间表与实机接口

export输出各机和合并路径事件CSV、共同时间表、原始事件、JSONL/Parquet、机器人与工具信息。记录任务顺序、关节与外轴、TCP/喷口位置、空程/加工/等待阶段、开胶关胶事件、计划与分配标识。空间5毫米采样之外保留事件与阶段端点，零位移事件不删除。完整字段与单位见[input_output.md](input_output.md)。

所有输出绑定当前输入及共同时间表。数据为计划指令，real_gun_io_observed=false；本SDK不生成或下发控制器程序。工程师实现控制器侧适配并完成现场测试，后续反馈用于迭代算法。

## 7. 当前效果与局限

普通Planner.optimize和Planner.export在真实工站完成164条完整路线，整批计划时间500.31199695659535秒，比上一轮516.3386657988681秒缩短3.103906390097013%。615060次规定采样机对检查通过，最小机间净距下界7.000194907895011毫米；109414行合并路径事件逐行与共同时间表一致。

四台共同开胶仍为1.7833867460932993秒，导轨累计112.2098851307822米。本次节拍改善来自共同时间压缩，未重新训练神经网络；增加并行加工和减少导轨位移仍是后续优化目标。计划时间与优化加导出墙钟976.6739494428039秒分别记录。实机和第二车型实验尚待补充。

安装后的184项软件测试通过，算法文件与实际500秒计算源码一致。软件测试与真实工站结果分别见PACKAGE_VALIDATION.json和REAL_STATION_VALIDATION.json，不能互相替代。

## 8. 仓库、下载与反馈

- 仓库：https://github.com/zzRakanzz/robot
- 开发分支：https://github.com/zzRakanzz/robot/tree/codex/neural-common-clock
- 本版源码：https://github.com/zzRakanzz/robot/blob/codex/neural-common-clock/glueplan_sdk-0.1.13.dev10-source.zip
- 本版wheel：https://github.com/zzRakanzz/robot/blob/codex/neural-common-clock/glueplan_sdk-0.1.13.dev10-py3-none-any.whl
- 安装后测试：解压源码，运行 `python -m unittest discover -s tests -v`。

反馈附SDK版本、输入摘要、运行编号、调用步骤、失败阶段和最小复现。现场CAD、人工程序和完整轨迹通过私有渠道传递。版本发布集中进行，保留工程师基线及一个开发回退版，避免混装旧代码。
