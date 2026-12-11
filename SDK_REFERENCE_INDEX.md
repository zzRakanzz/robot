# SDK版本与研究方法索引

| 用途 | 入口 | 版本与状态 |
|---|---|---|
| 当前已验工程交付基线 | [main](https://github.com/zzRakanzz/robot/tree/main) | 0.1.12rc1；164条、782.918124秒的已验批次 |
| 学习时序预约和普通共同时间修复 | [codex/neural-common-clock](https://github.com/zzRakanzz/robot/tree/codex/neural-common-clock) | 独立开发分支；以该分支README、安装包摘要和验证记录为准 |
| 工程师已收到的早期SDK | [原交付提交](https://github.com/zzRakanzz/robot/tree/213b44de45f59058023d8b557794ddc20e796121) | 0.1.6rc1；保留原版本测试结果，不能视为含最新时序网络 |

研究稿中的“学习时序预约的共同时间修复”源码、权重、调用链和计数说明见开发分支的[neural_common_clock.md](https://github.com/zzRakanzz/robot/blob/codex/neural-common-clock/neural_common_clock.md)。0.1.6rc1未包含第三个时序模型；此后专用预约分支和普通共同时间修复分别完成接入。比较文稿与代码时，请先记录下载分支、版本及安装包SHA256。

本次临时整备移除了主分支当前目录中0.1.6rc1的wheel、源码ZIP、对应旧校验清单和重复的旧SHA256SUMS.txt。未重写Git历史；旧交付可按原提交恢复。现场工站、客户CAD、原RAPID及完整客户轨迹通过私有渠道交接，SDK仓库只保存算法、权重、合成例子、文档和验收摘要。

`SDK_VALIDATION.json`记录本工程基线的安装和整批核验；`GITHUB_VALIDATION.json`记录发布后从GitHub重新拉取的文件摘要与93项安装测试。开发分支的`PACKAGE_VALIDATION.json`及单独的真实工站实验记录属于另一版本，不与基线成绩混写。

开发分支当前为0.1.13.dev7：预测高风险时刻优先进行实体驻留检查，GitHub下载后的124项安装测试通过。真实164条工站续算完成，仍保留原时间表；结果见REAL_STATION_VALIDATION.json；此前dev6的已验调用不替代dev7实验。保留dev6作为回退参考。当前分支已清理dev3安装包、源码包及校验清单，历史提交仍可恢复。工程基线及旧EXE仍为0.1.12rc1。
