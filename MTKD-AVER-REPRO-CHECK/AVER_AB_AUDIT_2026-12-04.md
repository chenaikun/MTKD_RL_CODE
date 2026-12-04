# AVER A/B 诊断包审计（2026-12-04）

输入：用户提供的 `/Users/monkey/Downloads/aver_lr_ab_diagnostics.tar.gz`。已解包到 `work/aver_ab_audit/aver_lr_ab_seed0`，只读分析；未执行包内训练源码，未连接云端。包中没有教师权重、学生 checkpoint 或原始 CIFAR 数据。

## 结论

两组实验执行完毕，结果汇总正确；B 的结果仍约为 78%，未复现论文 AVER 的 76.83%。日志显示两组在学习率分歧前已有训练数值差异，不能将最终 B−A 的 -0.27 个百分点全部归因于日程。当前能定位首次可见差异的位置，不能仅凭日志确定底层根因。

| 实验 | Best Top-1 | Last Top-1 | 最佳轮次 |
|---|---:|---:|---:|
| 历史 AVER | 78.38% | 78.09% | 210 |
| A_code | 78.31% | 78.09% | 206 |
| B_appendix | 78.04% | 77.73% | 182 |

## 已核实的执行证据

- 25 个源码快照文件的 SHA-256 均与 manifest 一致。
- 两组实际日志中的参数仅日程及 trial、输出路径及其派生名称不同。均 seed=0，workers=8，batch=64，240 epochs，init_lr=0.05，weight_decay=0.0001，CE/KD/feature=1/1/5，温度4，GPU单卡，resume为空。
- 历史与 A 的日志入口参数除名称/路径外一致。历史源码哈希未随历史训练保存，因此不能由此断言过去二进制环境完全一致。
- A、B 的 240 条学习率日志均符合各自计划；每组包含 187680 个 batch 记录（240×782）。
- 三组训练前教师测试精度均为 `[79.21, 78.76, 79.09, 79.17]`。此前进度文档的教师训练结果近似值与本次实际复测应区分。
- manifest 记录了同一组教师和数据哈希，监督脚本在每组启动前核验并完成运行；包中没有这些二进制文件，本地不能重新核算其哈希。
- 环境记录为 Torch 2.1.2+cu118、torchvision 0.16.2+cu118、CUDA 11.8、RTX 4090 D、Python 3.10.8。
- A 从 12 月 3 日 21:54:08 到 12 月 4 日 01:01:41；B 从 01:01:44 到 04:09:06（日志时间），顺序执行。
- 独立解析日志所得 Best/Last 与结果文件一致，最终最佳模型复测没有被误算为最后一轮。

## 首次差异与波动

忽略耗时，首轮 batch_idx=0 和 1 的已打印损失/准确率相同（只保留两位小数）。batch_idx=2 的累计 CE 首次可见差异：A=4.75，B=4.76。这意味着差异在第 3 个 batch 记录时已可见，不证明第 3 个 batch 才第一次产生底层张量差异。

首轮最终训练 Top-1 为 A=10.09%、B=9.25%；测试为17.07%/17.03%。两组首次参数更新前没有保存完整状态哈希，无法事后证明初始参数和输入逐元素一致。

前 100 轮：B−A 平均为 +0.2231 个百分点，平均绝对差为1.0743，最大绝对差6.39（第54轮）。第54轮训练准确率 A=84.77%、B=84.94%，而测试分别63.39%/69.78%。这是测试差距明显大于该轮训练差距的观测，不能直接认定为 BatchNorm bug。

历史与 A 使用相同日程，前100轮测试平均绝对差也为1.2456，最大达6.91（第97轮：历史71.79%、A64.88%）。但最后30轮平均绝对差仅0.093，末轮完全同为78.09%。因此早期单轮最大差不能作为最终精度随机方差的估计；也不能据此宣布所有实验结果无效。

## 随机性检查与证据边界

原入口确实调用 `random.seed(0)`、`torch.manual_seed(0)`，设置 `cudnn.deterministic=True`、`cudnn.benchmark=False`。未启用 `torch.use_deterministic_algorithms(True)`，未显式设置 CUBLAS_WORKSPACE_CONFIG。原数据路径是普通 CIFAR loader，没有使用 NumPy 随机抽样的对比学习分支。不能单凭没有 np.random.seed 就归因于 NumPy。

PyTorch 2.1.2 官方可重复性说明区分 cuDNN 确定性与全算子确定性，设置 seed/cuDNN 并不覆盖所有 CUDA 算子。源码 TransFeat 使用 adaptive_avg_pool2d；PyTorch 2.1.2 CUDA 实现对相应 backward 标记非确定性。它是严格诊断时应检查的候选路径，未被证明为本次差异根因。当前形状下是否发生实际非确定性，必须实测。

版本匹配的参考来源：

```text
https://raw.githubusercontent.com/pytorch/pytorch/v2.1.2/docs/source/notes/randomness.rst
https://raw.githubusercontent.com/pytorch/pytorch/v2.1.2/aten/src/ATen/native/cuda/AdaptiveAveragePooling.cu
```

## 下一步

保留两组结果，先不再跑240轮。已准备独立 `MTKD-AVER-REPRO-CHECK`，最多4个独立进程各10个batch，记录输入/初始化/输出/梯度/更新哈希，并用严格确定性模式报告不受支持的算子。只验证短程可重复性、定位阶段，不调整算法目标或强行匹配论文数值。

本次没有证明为什么官方代码的 AVER 比论文高，也没有证明 RL 必然无效。已得到的可靠事实是：当前教师和环境下，官方日程的两次 AVER Best 约78.3%，附录解释日程单次为78.04%。
