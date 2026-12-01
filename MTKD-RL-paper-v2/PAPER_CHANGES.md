# v2 修改范围与论文解释

日期：2026-12-01。来源为 MTKD-RL-paper v1（本地历史实验 best 77.87%、last 77.53%），原目录未被修改。原说明保存在 [PAPER_CHANGES_V1_HISTORY.md](PAPER_CHANGES_V1_HISTORY.md)，其中的强结论已由本文件修正。

## 保持的算法约定

- Agent 输出每样本两组归一化教师权重；使用现有 PolicyTrans 和 dynamic 融合。
- 学生损失为 CE + 加权 KL + 5 × 加权特征 MSE，默认首轮两个权重头固定为 1/M。
- 教师级 reward 为负的学生 CE、师生 KL、特征误差之和。
- Agent 目标是 `-mean_batch(sum_teacher(A*w))`，两个输出头相加。它采用奖励最大化方向，没有使用历史动作 log-probability。不是标准 REINFORCE，且不能声称与印刷 Eq. (7) 的减号逐字一致。
- 归一化继续采用 `minmax(R)-mean(raw_R)`，以隔离 reward 时序的影响。对负 reward 通常全正；共同基线在当前权重和为 1 的线性目标中不改变梯度，不再宣称真实训练存在负 advantage。
- 首轮 1/M 是 v1 为对齐 AVER 尺度采用的约定；论文 Algorithm 1 的全 1 并未被照搬。
- 保留学生学习率节点 150/180/210、agent 学习率 0.1 和逐个历史 batch 更新的频率。没有将论文/代码超参数差异混进本次修复。

## 修复与工程边界

1. 默认 reward 在 optimizer.step 后重新前向学生与适配器。明确采用同 batch、训练模式的统计量，恢复 BN 缓冲和随机状态，避免额外副作用。论文没有规定这些底层细节，故这是显式实现选择。
2. 同一入口提供 pre、post 和 uniform 开关；pre 是 v2 框架中的旧时序对照，不宣称逐位复现历史 v1。
3. 完整的 epoch 边界恢复，恢复两个优化器及所有训练模块、随机状态和历史 best；检查源码、教师文件和训练配置。latest/best 采用原子文件替换，并可修复 last 已保存但 best 尚未落盘的中断情况。
4. 评估分支不构建教师或优化器，兼容历史 DataParallel 键名；旧 checkpoint 仅可评估，不用于声称完整连续的 v2 恢复。
5. 每个特征对齐分支从原始学生特征出发，支持不同教师目标空间尺寸。当前四教师同尺寸的输出已与旧行为比较。
6. 两个权重头和 reward 均按全 epoch 统计，保留配置、源码及教师哈希。均匀/相同权重的 argmax 有并列偏置，日志同时记录 tie_fraction。
7. 本次重写的入口只支持单 GPU CIFAR-100，CPU 用于诊断。保留旧训练数据增强与每轮 test 选 best 的协议；采用独立 DataLoader 随机流和 worker seed，保证本版对照可匹配。

## 尚未证明

修复回报时序不等于解决论文的全部信用分配或目标设计问题。线性策略目标仍可能产生高度集中的权重；该现象是否影响泛化需要真实数据对照。没有证据保证 v2 超过 78.38% AVER 或达到论文数值。

实际操作见 [UPLOAD_AND_RUN.md](UPLOAD_AND_RUN.md)。
