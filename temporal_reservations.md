# 时序预约学习

开发版本0.1.10.dev1新增空间交叉注意力与因果时序注意力网络。它对关胶驻留、推进和预约调整的候选排序；任务覆盖、完成时间、关胶条件及实际净距仍由原规划流程处理。

## 输入和网络

每个输入包含两台机器人的8个连续指令状态，相邻状态间隔100毫秒。模型预测最后一个状态之后300毫秒的机器人间干涉风险。机器人ID、胶路ID、现场关节角表和实际碰撞判断不作为学习特征。

各轴输入包括其空间位置、轴方向、归一化轴值、归一化变化速度、轴类型、上下限余量和在运动链中的相对次序。每台机器人的轴数可以不同。工具出口、虚拟末端、喷射方向、开胶状态和加工阶段构成机器人对的补充特征。以工件坐标方向表示空间量，以初始基座中心和站位包络归一化平移和长度；工站整体平移或转向不改变同一相对运动的特征。

共享的轴编码器和轴间交叉注意力描述两台机器人的空间关系；真实时间间隔与相对时间输入因果注意力，输出未来干涉风险分值。模型有19013个参数，推理只依赖NumPy。多台机器人使用同一网络逐对计算，候选按当前名册的全部相关机器人对评分。

SDK的默认研究方法已将模型接入预约修复。预计完工时间相同的候选，优先检查预测风险较低者。等待点仍来自实际关胶路线，模型不直接改写关节角，也不改变导轨所属区间。

## 训练和结果

当前数据含5284个样本，其中511个目标状态有干涉，4773个目标状态通过机器人间7毫米净距判断。标签来自原始CAD距离计算。输入历史由已有有向指令片段或驻留指令重建，结束于目标状态之前300毫秒；它们是规划中的局部运动假设，不是实机传感记录。

按完整胶路组合分组，训练2851个、验证1432个、测试1001个样本；同一胶路组合不跨集合。种子20261211，固定40轮训练，训练和测试均未用胶路编号选择喷口或关节角。

| 测试指标 | 时序网络 | 仅当前状态及速度 |
|---|---:|---:|
| AUC | 0.993792 | 0.992480 |
| 48个干涉样本识别数，阈值0.5 | 47 | 46 |
| 953个正常样本误报数，阈值0.5 | 21 | 21 |
| Brier分数，越小越好 | 0.021543 | 0.022229 |
| 对数损失，越小越好 | 0.121200 | 0.117879 |

以上是当前车型的分组测试结果，不能代替整批加工时间、跨车型实验或实机实验。相同数据和模型规模的当前点识别实验中，时序模型没有优于当前状态模型；因此本版明确采用提前预测目标。全部实验结果保留，后续用相同任务集合比较整体规划效果。

PyTorch与NumPy推理对照、机器人角色交换、轴数量填充和轴标记排列均已检查。模型文件及数据摘要见`neural_temporal/training_summary.json`。SDK正常调用的运行记录与完整加工时间表单独保存，不以训练指标代替。

## 单独调用

```python
from glueplan.temporal import TemporalReservationRanker, encode_history

# describe(robot_id, state)由具体机器人的运动学实现提供。
model = TemporalReservationRanker(checkpoint_path)
features = encode_history(history, describe,
                          origin_world_m=station_origin,
                          length_scale_m=station_scale,
                          reference_rotation_world=workpiece_rotation)
result = model.score_features(features)
# result['collision_risk_score']用于候选排序。
```

`history`每项包含`time_s`、`robot_a`、`robot_b`和`state_a/state_b`；状态包含各轴值、工具符号、开胶状态和阶段。`describe`返回轴值、轴限、各轴的世界位置与方向、移动轴标记、工具物理出口、虚拟末端、喷射方向和虚拟延长量。返回数组长度由模型实际轴数决定。现有ABB＋导轨适配器从工站模型和工具定义生成这些数值；其它结构机器人应提供同一描述接口和相应的运动学、碰撞计算。

## 继续训练

源码中的`training/train_temporal_reservations.py`接受私有数据目录与输出目录。数据目录包含`manifest.json`和`temporal_dataset.npz`；NPZ中为`axes`、`axis_mask`、`context`、`time_mask`、`labels`和`split`。`split`分别用0、1、2表示训练、验证和测试。清单包含数据SHA256、各集合数量和`forecast_horizon_s`。数组由`encode_history`生成；标签由目标时刻的实际几何计算提供。

```bash
python -m pip install ".[training]"
python training/train_temporal_reservations.py --data /private/feedback --output /private/model
```

训练脚本同时输出时序模型和去掉历史的对照模型，保留完整训练曲线和测试结果。部署模型后，应比较相同任务、导轨及计算预算下的整批规划结果，再更新交付版本。客户CAD、原始程序及完整轨迹不随公共SDK上传。
