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
