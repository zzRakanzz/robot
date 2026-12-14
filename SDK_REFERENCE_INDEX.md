# GluePlan SDK 0.1.13.dev12

[安装包](glueplan_sdk-0.1.13.dev12-py3-none-any.whl) · [源码、训练与示例](glueplan_sdk-0.1.13.dev12-source.zip) · [校验值](SHA256SUMS-0.1.13.dev12.txt) · [工程师交接](ENGINEER_HANDOFF.md)

开发分支提供从空结果目录启动的连续求解和断点续算。工程师现有 EXE 及 [main 联调版本](https://github.com/zzRakanzz/robot/tree/main) 保持不变。历史版本从 [dev11 提交](https://github.com/zzRakanzz/robot/tree/56c090a58188ad3f544066b384331781be08f51e) 获取。

## 使用步骤

1. 下载 wheel 和同版源码 ZIP，解压源码。使用宿主软件实际调用的 Python 3.11 或更高版本，安装依赖与 SDK。
2. 在源码根目录运行下方命令。输入需为已登记的工站包，原始 CAD 和控制器文件须先按[输入说明](input_output.md)处理。
3. 以 fleet_result 消息的 complete 判断全批仿真是否完成。未通过的任务与实机执行资格另行评估。

```powershell
python -m pip install "./glueplan_sdk-0.1.13.dev12-py3-none-any.whl[geometry,solver,export]"
python -c "import glueplan; print(glueplan.__version__, glueplan.__file__)"
```

安装命令在 wheel 所在目录执行。Windows 缺少匹配的 python-fcl 依赖时，可使用已部署几何运行库的解释器，详见交接指南。

## 本次实测范围

安装包通过 974 项测试。基于同一批 132 条已连通路线，缩短末机关胶等待后，完工时间由 389.601 s 降至 373.216 s，四机同时开胶 0.429 s。独立安装包与源码的七轴指令及六对机器人检查结果一致。164 条空目录全量实验仍在进行。历史 dev11 的 164 条结果复用了早期路线，两个任务集不能直接比较节拍。

[安装测试](PACKAGE_VALIDATION.json) · [联合核验](REAL_STATION_VALIDATION.json) · [对照结果](CURRENT_BENCHMARK.json) · [更新记录](CHANGELOG.md)
