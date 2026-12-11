# SDK开发版交接

推荐用0.1.13.dev9开展新一轮算法测试。已交给工程师的0.1.12rc1及对应EXE保持原样，便于比较；dev8仅作回退。不要将两版文件混装在同一个Python环境。

## 输入与运行

1. 提供`station.json`和规范化`workspace`，包括机器人模型、各实例站位、初始各轴值、导轨断口与行程、车身CAD与坐标、工具喷口及胶路。字段见[input_output.md](input_output.md)。
2. 通过`import_station`固定解包目录，使用独立`results_dir`创建`Planner`。输入新车型后，调用`allocate → plan/verify → optimize → export`；SDK按真实输入生成候选及几何核验，不读取固定胶路编号的演示答案。
3. 已有车型续算时保留整个结果目录，包括`paper_mode_feedback/provider.json`及`paper_closed_loop`中的关联分配。后续生成的模式和待续的子分配不一定都在一个批次文件夹中；只复制父批次会漏掉依赖。
4. 只有`accepted=true`且`joint_verified=true`的完整共同时间表进入执行与导出。预算不足保存恢复状态；继续调用原SDK接口，不修改场景或内部搜索阶段来制造通过。

## 本版算法

可达模式先进入分配；运行中的空间或时序失败反馈到相应的路线、模式或预约搜索。空程重新参数化采用当前运动限制，时序网络根据实际两机历史排序候选，随后由原几何模块检查完整机器人与工具。三种搜索方向在正常`optimize`调用中轮转。通用低层接口允许不同机器人数量与轴数；当前直接从原始CAD生成路线的实际适配器为ABB IRB4400＋E1，其他机器人需要对应运动学和几何适配。

本版沿用三组已训练权重，没有新增训练。网络不存储按车型或胶路编号指定的绝对关节角；训练入口与数据数组要求见[temporal_reservations.md](temporal_reservations.md)。私有CAD、源RAPID和完整轨迹不放入公共SDK。

## 输出与已验效果

公开`Planner.plan`和`Planner.export`已读取同一164条、572.004045秒时间表；四机共同开胶1.783387秒。每机5毫米路径事件CSV、合并CSV、共同时间表、原始事件、JSONL/Parquet及机器人和工具信息均已生成。合并路径事件CSV为84,413行；七轴、TCP/喷口、开关胶和任务完成事件顺序检查通过。输出是计划指令，`real_gun_io_observed=false`，不替代控制器程序与现场标定。

同输入配对试验中，网络组和数值组的最终节拍相同；新增机对查询分别为57,835和60,736，墙钟耗时558.298秒和695.327秒。完整记录见[整批复测](REAL_STATION_VALIDATION.json)和[排序对照](TEMPORAL_ORDERING_BENCHMARK.json)。当前只有一套真实车型数据，跨车型和真机实验由后续输入补充。

## 仓库与复现

- 仓库：https://github.com/zzRakanzz/robot
- 当前开发分支：https://github.com/zzRakanzz/robot/tree/codex/neural-common-clock
- 下载源码后按README安装依赖，运行`python -m unittest discover -s tests -v`。
- 保留输入摘要、分配编号、计划摘要及SDK版本。测试反馈提交失败阶段、最小复现输入和错误记录；客户模型及现场数据通过私有渠道传递。
