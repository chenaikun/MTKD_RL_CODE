**MTKD-RL 实验汇报与代码阅读笔记（2026-12-04）**

阅读目的：能解释每个版本的动机、具体修改、验证证据和结论边界。以下行号依据本次读取的本地文件；云端若另有修改，需要核对哈希后再认定一致。代码由工具辅助编写、检查时，应按实际过程说明；这份笔记用于理解和核验，不能代替自己阅读代码。

**1. 今晚先讲清楚的结论**

目前完成的是 CIFAR-100 上的单模态、多教师图像分类蒸馏复现和实现审计，尚未实现 RGB–红外检测、雷达融合、场景 DQN、检测 mAP 回报或边缘实测。

已得到可运行的 AVER 和原始 RL，以及两个修改版。原始 AVER best 78.38%，原始 RL 78.08%，v1 77.87%，v2 post 77.92%。截至当前，完整 RL 实验都没有超过本地 AVER。不能把 v2 的工程修复讲成已验证的精度创新。

复现过程中发现了论文文字与发布实现的差异，以及本机原配置的可重复性问题。先后进行了学习率 A/B 和前 10 个 batch 的状态诊断。严格 A/B 两组均已完成240轮：A Best/Last为78.44/78.40，B为78.19/77.96，前100轮测试精度最大差为0。用户已提供status，确认completed及prefix_verified_epochs=100，前100轮已记录状态最终核验通过。

**可直接讲的约两分钟版本：**

> 我先在 CIFAR-100 上建立了多教师蒸馏基线，学生是 ShuffleNetV2，教师是 RegNetY-400MF、RegNetX-400MF、ResNet32x4 和 WRN-28-4。四个教师参数是按发布代码自行训练的，学生统一跑 240 轮、seed0。
>
> 等权 AVER 的 best 是 78.38%，原始 RL 是 78.08%，暂时没有复现出 RL 相对于本地等权基线的优势。因此我先做了实现核对，没有继续扩展学生数量。
>
> 核对发现，原代码把每个样本的集合损失转为一个共同回报，再用指向全 1 的 BCE 更新 softmax 权重；论文则描述教师级回报及奖励加权更新。我建立了独立 v1 对照，但 best 为 77.87%。进一步检查发现回报仍来自更新前的输出，因此 v2 增加了更新后的重新前向，并控制额外 BatchNorm 和随机状态副作用，同时补全续训、评估和策略统计。v2 post 完整训练是 77.92%，仍未超过 AVER。
>
> 另一个差异是发布代码使用 150/180/210 学习率节点，论文附录写 100/150。普通 A/B 得到 78.31% 和 78.04%，但两组在日程分叉前已不一致。短程哈希诊断确认原配置首次差异出现在第一批梯度，严格配置前十批一致。严格 A/B 已得到78.44%和78.19%，前100轮测试精度一致；前100轮已记录状态核验也已通过。本次换日程的Best差为-0.25个百分点，两组仍明显高于论文AVER均值。后续先固定可信基线，再做同实现条件下的等权和策略对照，之后迁移到公开 RGB–红外检测数据。

**2. 根目录每一项是什么**

根目录：`/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE`。

| 目录/文件 | 用途与实际状态 | 该怎么使用 |
|---|---|---|
| `MTKD-RL/` | 本地目前为空的 gitlink 占位；不能当成本机可读的原源码 | 云端同名目录才是实际克隆仓库，用户已提供 commit `4e2b62adb2bab0d3fde4118e19c4ac2fb8006991` |
| `MTKD-RL-annotated/` | 原项目的可读副本及阅读说明 | 本次逐文件比较：与下载的云端 A/B 原源码快照相比，Python 文件只有 `setting.py` 不同；不要把目录名理解为新算法 |
| `MTKD-RL-paper/` | 修改版 v1，保留 77.87% 实验对应版本 | 主要修改 `train_loops.py` 和 `train_student_rl.py`，新增策略更新测试 |
| `MTKD-RL-paper-v2/` | v1 的修复与受控对照入口，post/pre/uniform 三种设置 | 已完成 post 240 轮；pre 只确认 20 轮；uniform 有程序等价性测试，没有完整 240 轮成绩 |
| `MTKD-AVER-LR-AB/` | 原版 AVER 学习率对照工具 | 不改原训练逻辑；从日志恢复配置、保存源码快照并运行 A/B，两组已完成 |
| `MTKD-AVER-REPRO-CHECK/` | 前十批可重复性探针 | 原设置两次、严格设置两次；已经完成；不是新的完整精度实验 |
| `MTKD-AVER-STRICT-AB/` | 严格设置下的学习率 A/B | 继承前次源码/教师/数据，新增状态记录；两组240轮完成，前100轮已记录状态最终核验通过 |
| `MTKD-AVER-STRICT-AB.tar.gz` / `.sha256` | 上述工具的上传包与校验值 | 压缩包不是另一个实验或新的模型 |
| `MTKD_RL_PROGRESS.md` | 历史进展和终端结果记录 | 有旧判断及后续更正，不宜只读其中某个历史段落 |
| `Yang 等 - 2025 - …pdf`、`tmp/` | 本地论文及参考材料 | 本笔记公式页码按本地 11 页 PDF；不要混用其他版式页码 |
| `.git/`、`.vscode/` | 版本记录、编辑器配置 | 不属于模型改动 |

云端输出在 `/root/autodl-tmp/mtkd/checkpoints/` 下，不应将代码目录与结果目录混为一谈。v2 post 的结果目录虽叫 `student_rl_v2_smoke`，实际已续训到 240 轮，不再只是两轮 smoke。

**3. 论文到底做什么，和当前课题是什么关系**

依据本地论文第 3–4 页 Eq.(2)、Eq.(5)–(8)，第 5 页 Table 1，以及第 8 页附录 A.1/A.2。

教师先训练并冻结。学生每批接收真实标签监督，同时模仿多个教师的分类输出和中间特征。策略网络在训练中为每个样本生成两组教师权重：一组用于 logit 蒸馏，一组用于 feature 蒸馏。

简化成一个样本的学生损失：

```text
L_student = CE(student, label)
          + Σ_m w_logit[m] × KD(student, teacher_m)
          + 5 × Σ_m w_feature[m] × MSE(adapter_m(student_feature), teacher_feature_m)
```

AVER 把两组权重均设为 `1/4`。当前 AVER 计算的是“分别对四个教师计算损失后求平均”，不能笼统讲成“先把四个教师 logits 直接平均，再做蒸馏”。实际计算见 [原版 train_loops.py:121](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_loops.py:121)。

温度 KD 实现用 `KLDivLoss(log_softmax(student/T), softmax(teacher/T)) × T²`，见 [utils.py:124](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/utils.py:124)。特征损失把每样本特征展平后对元素求平方误差均值，见 [FeatureMSELoss:6](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/distiller_zoo/feature_mse_mtkd_rl.py:6)。当前使用 `features[-2]` 的单个空间特征层，不是已经实现了浅、中、深三层蒸馏。

策略相关概念必须区分：

| 概念 | 当前代码实际含义 |
|---|---|
| state | 每个教师的全局特征、分类 logits、教师对真实标签的 CE，以及师生特征余弦相似度、师生 KD 差异；不是天气/雷达状态 |
| action | 每个样本的四个 logit 权重和四个 feature 权重；每组非负且和为 1 |
| agent 结构 | 共享 MLP：拼接输入→128 隐层→ReLU→两个 softmax 输出头；不是 DQN |
| 三种权重来源 | 策略预测、教师置信度、师生差异；每种来源先给出四教师权重 |
| `dynamic=true` | 学习上述三种来源的融合系数；`false` 仍有策略网络，只将三种来源各乘 1/3 |
| `mixing_logit` 长度 3 | 三种来源的融合比例，不是三个教师；教师权重长度为 4 |
| 推理部署 | 最终单个学生做分类；教师、训练策略和用于蒸馏的适配器无需作为分类推理依赖 |

状态构造见 [v2 train_loops.py:92](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_loops.py:92)，网络与融合见 [models/policy.py:23](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/models/policy.py:23)。该策略文件在原版、v1、v2 间没有改动。这里训练状态用到真实标签，是训练阶段的权重分配；不能直接将它原样部署为测试时的场景决策器。

与拟定课题的关系：当前仅验证“多教师→动态权重→轻量学生”这个方法环节。公开 RGB–红外数据集、异构检测教师、小目标蒸馏、延迟回报、场景调制都属于后续研究。不能把现阶段叫作已完成多模态集合智能体检测。连续融合权重的算法选择也尚未落实，当前代码没有经验回放式 DQN 或双目标网络。

**4. 与论文设置对齐到什么程度**

| 项目 | 论文/附录 | 本地实际或已知差异 |
|---|---|---|
| 对应位置 | Table 1：ShuffleNetv2 行 | 只覆盖此学生及对应四教师，未完成整张表 |
| 对比方法 | AVER(KD+FitNet)，76.83±0.34；MTKD-RL，78.39±0.14 | 不能用 AVER(KD) 的 75.77±0.18 当当前特征蒸馏基线 |
| 重复次数 | Table 1 标注 3 runs | 当前完整实验主要 seed0；不是均值±标准差 |
| 输入与增强 | CIFAR-100，32×32，随机裁剪、翻转 | 保留官方数据增强；不是多模态数据 |
| 学生训练 | 240 轮、batch64、SGD、momentum0.9、weight decay1e-4、初始 lr0.05 | 对应参数基本一致；代码使用 Nesterov |
| 蒸馏系数 | Eq.(2) α=1、β=5 | CE/KD/feature 系数为 1/1/5；温度4来自代码配置 |
| 学习率日程 | 附录写 100/150，原文还写 multiplied by 10 | 发布代码是 150/180/210、乘0.1；B 用100/150并乘0.1是显式解释，不是作者已确认协议 |
| 教师权重 | 论文实验预训练教师 | 本地自行训练；未确认取得作者实验原始 checkpoint |
| 首轮权重 | Algorithm 1 写全1 | 原始 RL 全1；v1/v2 改成1/4以对齐 AVER 尺度，属于主动设计选择 |
| reward/策略更新 | Eq.(6) 教师级回报；Eq.(7) 与文字的方向存在歧义 | 发布实现与公式不一致；v1/v2 按奖励最大化解释实现线性目标 |
| GPU | 附录单 NVIDIA4090 | 下载诊断包记录 RTX4090 D；不因此宣称硬件导致精度差 |
| 模型选择 | 表格未提供足够细节确认所有选择过程 | 我们沿用每轮 test、保存最佳模型的代码协议，并同时报告 Last；不能把 Best 称为未参与选择的独立测试估计 |

教师精度采用学生训练前实际复测值：

| 教师 | 论文 Table1 | 本地 A/B 日志复测 |
|---|---:|---:|
| RegNetY-400MF | 78.87 | 79.21 |
| RegNetX-400MF | 79.15 | 78.76 |
| ResNet32x4 | 79.59 | 79.09 |
| WRN-28-4 | 79.37 | 79.17 |

早期教师训练记录是79.20/78.78/79.09/79.16，与本次复测有小差异；汇报当前 A/B 应使用上表并注明“训练前复测”。三个教师低于论文，不能简单说“教师更强所以 AVER 高”。教师差异的净影响尚未量化。

教师训练脚本默认 weight decay 是5e-4，学生是1e-4，不要混写。见 [train_baseline.py:32](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_baseline.py:32)。学生日程入口见 [train_student_avg.py:88](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_student_avg.py:88)，实际公式见 [utils.py:141](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/utils.py:141)。

虽然原入口还定义 `--lr=0.1`，每轮训练开始会调用 `adjust_lr`，实际取 `--init-lr=0.05`。epoch150/180/210 是零基编号，对应人类第151/181/211轮。最后一段实际 lr=0.00005，四位小数日志可能显示0.0001。

**5. 原始 RL 与 v1：真正改了什么**

本次用文件内容和 AST 做比较。相对本地原版副本，v1 的共同 Python 文件只改了 `train_loops.py` 和 `train_student_rl.py`，新增 `tests/test_agent_update.py`。模型结构、`PolicyTrans`、KD 和 MSE 定义未改。

| 改动 | 原版位置 | v1 位置 | 意义与边界 |
|---|---|---|---|
| 集合回报→教师级回报 | [train_loops.py:277](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_loops.py:277) | [train_loops.py:295](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_loops.py:295) | 原版每样本1个回报，v1变成B×4；每个教师分别由CE、KD、MSE给出回报，对应Eq.(6)的粒度 |
| 回报归一化 | [train_loops.py:284](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_loops.py:284) | [train_loops.py:29](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_loops.py:29) | 原版跨batch标准化再截断到0–1；v1每样本跨教师min-max，再减原始回报均值 |
| 策略目标 | [train_loops.py:38](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_loops.py:38) | [train_loops.py:55](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_loops.py:55) | BCE对全1→负的奖励加权权重和；logit与feature头共同优化 |
| 首轮全1→1/4 | [train_loops.py:241](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_loops.py:241) | [train_loops.py:257](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_loops.py:257) | 对齐AVER损失尺度；不是照搬论文Algorithm1 |
| 显式损失系数 | [train_loops.py:272](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_loops.py:272) | [train_loops.py:291](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_loops.py:291) | 让ce_weight、kd_weight实际生效；默认都为1时这项不改变数值 |
| 多保存策略/适配器状态 | [train_student_rl.py:327](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_student_rl.py:327) | [train_student_rl.py:333](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_student_rl.py:333) | v1增加保存字段，但当时没有补全恢复流程，不能称完整续训 |

原版策略目标的直观问题：共同非负回报r乘以指向全1的BCE，在softmax和为1约束下，相当于鼓励 `-r Σ log(w_m)` 尽可能小。对自由权重且r>0，其最小值在等权附近。这提供了原版动作接近0.25的一种目标层解释，不是已经证明的最终掉点根因。

v1/v2策略目标是：

```python
loss_logits = -(agent_pred[0] * rewards).sum(dim=-1).mean()
loss_feature = -(agent_pred[1] * rewards).sum(dim=-1).mean()
loss = loss_logits + loss_feature
```

这里“教师维度求和、batch维度求均值”。v1旧注释里 `mean_m` 和“完全对应Eq.(7)”的说法不准确，v2已作说明。reward已detach，没有穿过学生更新进行高阶反传，也没有历史动作的 `log π(a|s)` 项，因此不能介绍成标准REINFORCE，更不能说是DQN。

三个必须理解的限制：

1. 论文Eq.(7)印刷的减号与“提高高奖励动作权重”的文字存在方向歧义。当前代码采用奖励最大化方向，不声称逐字一致。
2. `minmax(R)-mean(raw_R)` 在负回报下通常全正，例如R=[-1,-2,-3,-4]会得到约[3.5,3.167,2.833,2.5]。不能说已保留正负advantage。但共同基线b在Σw=1的线性目标中只产生常数项b，不改变梯度；“全正”不能直接当作bug或掉点原因。
3. 固定回报下最大化ΣA_m w_m，可能把权重推向回报最高的教师。v1/v2近one-hot具有目标层解释，是否损害泛化需要消融，不应当作已证实因果。

**6. v2：重点修复回报时序和实验完整性**

v1 的 `optimizer.step()` 后仍使用之前算出的 logits 和 feature。参数更新不会使旧张量自动刷新。这是明确的代码语义问题：回报仍描述更新前的学生。

```text
v1：旧前向 → 学生更新 → 用旧输出计算reward
v2 post：旧前向 → 学生更新 → 同一输入重新前向 → 计算reward
v2 pre：保留旧输出回报，作为同一v2入口中的时序对照
```

v2为适配器也重新前向。额外前向保留训练模式，使用该batch统计；保存并恢复BN缓冲；重放首次前向前的随机状态，并在结束后恢复当前随机状态，尽量复用随机掩码、避免多更新一次BN或改变后续随机流。这些是显式实现选择，论文没有规定到这个粒度。

| v2改动 | 代码入口 | 检查证据/边界 |
|---|---|---|
| post/pre回报分支 | [train_loops.py:329](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_loops.py:329) | [测试:110](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/tests/test_v2.py:110) 检查post等于更新后计算值，pre见142 |
| 第二次前向的BN/RNG保护 | [rl_runtime.py:64](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/rl_runtime.py:64) | [测试:182](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/tests/test_v2.py:182) 检查异常时也恢复 |
| policy/uniform对照开关 | [train_loops.py:286](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_loops.py:286) | [测试:163](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/tests/test_v2.py:163) 等权学生梯度与AVER匹配；不代表已跑完整uniform实验 |
| 完整epoch边界保存恢复 | [rl_runtime.py:93](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/rl_runtime.py:93)、[恢复:119](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/rl_runtime.py:119) | 保存学生、agent、适配器、两个优化器、next_epoch、best、RNG和loader随机流；[测试:296](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/tests/test_v2.py:296) |
| DataParallel键兼容 | [rl_runtime.py:18](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/rl_runtime.py:18) | 去除旧`module.`前缀；旧checkpoint只用于评估，不假装能完整续训 |
| 真正的evaluate分支 | [train_student_rl.py:195](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_student_rl.py:195) | 不加载教师/策略、不构建优化器、不训练；[测试:302](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/tests/test_v2.py:302) |
| 独立数据随机流与worker种子 | [dataset/cifar100.py:73](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/dataset/cifar100.py:73)、[入口:172](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_student_rl.py:172) | 保留增强，但改变随机数管理；因此历史v1与v2不是逐位一致的单变量对照 |
| 每个教师独立对齐特征 | [models/util.py:172](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/models/util.py:172) | 不再循环覆盖feat_s；混合尺寸有意义；当前默认四教师同尺寸，不声称是当前掉点原因 |
| 全样本策略统计 | [rl_runtime.py:151](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/rl_runtime.py:151) | 两个头的均值、熵、最大权重、近one-hot比例、argmax比例及回报分布 |
| 配置/源码/教师校验 | [train_student_rl.py:73](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_student_rl.py:73)、[源码校验:204](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_student_rl.py:204) | 防止换了算法或教师仍续训到同一实验目录 |

v2没有修改PolicyTrans结构、学生骨干、教师骨干、温度KD及特征MSE定义。agent仍SGD lr0.1，学生日程仍150/180/210。默认agent_step=1000，而每轮782个batch，因此在epoch末遍历已保存batch，一批一次策略更新，约782步/轮；不是每1000轮更新，也不是每个epoch只优化一次。

本地历史19项CPU测试通过；真实结构测试用随机教师权重和合成图像，不能当成精度验证。首次云端测试有一项CPU/CUDA比较错误，之后只修正测试设备处理；训练主算法未因这一项修改。用户已完成GPU smoke及post完整训练。程序正确性修复不会自动保证准确率提升。

**7. 已完成结果如何读**

以下完整学生实验均为240轮、seed0。Best为训练过程中最高测试Top-1，Last为最后一轮；最后一次“加载最佳模型再测”不能误记成Last。

| 实验 | Best Top-1 | Last Top-1 | Best人类轮次 | 解释 |
|---|---:|---:|---:|---|
| 历史AVER | 78.38 | 78.09 | 210 | 原代码等权基线 |
| 原始RL | 78.08 | 77.81 | 194 | 相对历史AVER -0.30个百分点 |
| paper v1 | 77.87 | 77.53 | 尚未核实 | 改动不止一项，不能当单因素消融 |
| paper v2 post | 77.92 | 77.59 | 192 | 相对历史AVER -0.46个百分点；相对v1 +0.05不足以证明时序改善 |
| A_code复跑 | 78.31 | 78.09 | 206 | 普通设置150/180/210 |
| B_appendix | 78.04 | 77.73 | 182 | 普通设置100/150；Best相对A -0.27，Last -0.36 |
| strict A_code | 78.44 | 78.40 | 212 | 150/180/210；前100轮测试精度与B一致 |
| strict B_appendix | 78.19 | 77.96 | 225 | 100/150；Best相对A -0.25，Last -0.44；前100轮已记录状态核验通过 |

20轮短程另列：v2 pre Best/Last均65.38；v2 post Best65.74、Last65.26。post的Best高0.36，而Last低0.12，不支持“post稳定提分”。pre未完整跑240轮，不能与post完整结果直接比较。

v2 post在第20轮统计到logit平均最大权重约0.9701，约81.294%样本最大权重≥0.99；平均教师权重约[0.3386,0.000234,0.3486,0.3125]。意思是每个样本多偏向某一教师，选择分散到第1/3/4个教师，不是全数据只用同一教师。这只是第20轮统计，不能当第240轮统计。

为什么还不能解释论文差距：历史AVER比论文均值高1.55个百分点；Last78.09也高1.26，单靠选Best解释不够。普通100/150实验仍78.04，说明这一次更换日程没有把结果带到76.83，但数值影响尚受重复性干扰。不同教师权重、随机种子统计及其他协议差异仍待核实，不要挑一个未经验证的原因定论。

**8. 为什么又做 A/B、短程探针和严格 A/B**

这三套是控制实验和诊断工具，不是三个新的蒸馏算法。

| 工具 | 要回答的问题 | 做法与定位 | 已知结论 |
|---|---|---|---|
| 普通LR A/B | 代码日程与附录解释日程是否影响AVER？ | [experiment.py:24](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-LR-AB/experiment.py:24)定义节点；[125](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-LR-AB/experiment.py:125)准备快照和参数；[204](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-LR-AB/experiment.py:204)验证文件；[99](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-LR-AB/experiment.py:99)正确提取Best/Last | 两组完成，但前100轮已不同，-0.27不能全部归于日程 |
| 短程可重复性 | 同条件重复运行，最早在哪一步不同？ | [probe.py:69](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-REPRO-CHECK/probe.py:69)包装训练路径；[163](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-REPRO-CHECK/probe.py:163)按阶段比较 | 原配置在batch0的gradients首次不同；strict前10批记录一致 |
| strict A/B | 更充分控制计算重复性后，日程效应多大？ | [experiment.py:23](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-STRICT-AB/experiment.py:23)继承旧manifest；[strict_train.py:115](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-STRICT-AB/strict_train.py:115)启用严格设置；[37](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-STRICT-AB/strict_train.py:37)检查差异；[67](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-STRICT-AB/strict_train.py:67)逐轮记录 | 两组240轮完成，Best为78.44/78.19；前100轮精度差0，前100轮已记录状态核验通过 |

普通A/B审计已核实25个快照文件哈希、启动配置和实际240轮日程；每组240×782=187680个batch记录。前100轮最大测试差6.39个百分点发生在人类第54轮。旧日志第三批才出现两位小数差异，不代表底层第三批才开始不同；后续探针定位到第一批梯度。

原版已设Python/Torch seed与cuDNN确定性，但这次探针没有保证两次梯度逐位一致。strict同时启用 `torch.use_deterministic_algorithms(True)` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 后，前十批记录一致。这里改变了两个运行设置，尚未单独定位是哪一个设置、哪个算子起作用。不能宣称已找到具体CUDA算子bug。

strict A/B前100轮记录每轮训练前后的学生、适配器、优化器、Python/Torch RNG、模块模式以及输入序列哈希；B对照A，差异即停止。最终还核对前100轮测试精度，见 [baseline_utils.py:301](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-STRICT-AB/baseline_utils.py:301)。这不是保存所有中间激活，也不保证跨机器、跨版本、所有seed一致。

工具修复也应如实记录：探针首版将命令参数切片写成`[2:]`，重复传入训练脚本名而在argparse退出；已改`[3:]`，见 [probe.py:144](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-REPRO-CHECK/probe.py:144)，补参数解析测试。该错误发生在训练开始前，不影响此前240轮结果。

**9. 老师可能问的问题与准确回答**

| 问题 | 建议回答 |
|---|---|
| 你现在的方法比AVER强吗？ | 当前没有。原RL和两个修改版均未超过本地AVER；这阶段成果是复现、差异定位和可控实验框架。 |
| v2为什么没明显提高？ | 修复保证回报使用更新后输出，但目标设计是否提供有效教师信用分配仍不确定。还不能把权重集中认定为掉点原因。 |
| 你为什么敢改论文？ | 我区分发布代码差异、工程bug和主动设计。v1/v2是明确解释下的对照版本，不称作者唯一正确实现。 |
| 是不是只改了reward时序？ | v2提供内部pre/post单变量开关，但历史v1到v2还改了数据随机流和工程入口；不能用历史v1与v2的0.05差值证明时序效果。 |
| 为什么先不跑表1其他学生？ | 当前主学生尚未观察到RL增益，先解决比较条件和训练行为，再扩展模型能减少无效计算。 |
| 教师是不是官方发布权重？ | 目前用官方训练流程自行训练；目录叫official_teachers不表示作者提供。 |
| 为何同seed还不同？ | 我们实际记录到原配置第一批梯度不同；严格设置短程一致。固定seed不足以作为当前环境逐位一致的证据。 |
| 这能解释AVER高于论文吗？ | 不能。它解释比较时存在数值重复性干扰，没有解释论文均值差距。 |
| 为什么不把AVER调到76.83？ | 应固定实际复现基线并与RL公平比较；不能以压低基线为优化目标。 |
| 你实现的是DQN吗？ | 不是。是共享策略网络输出连续权重的直接奖励加权目标，没有Q值、Bellman目标或目标网络。 |
| 1/M首轮有什么意义？ | 保持初始KD/feature损失与AVER尺度一致；四教师全1会使相同单教师损失之和比平均大4倍。这是主动约定。 |
| 所有reward都负，为何还可比较？ | 例如-1优于-4，表示损失更小；min-max保留相对排序。共同基线是否为负不等于策略无法降低某些权重。 |
| 策略训练时用了标签，会泄露测试信息吗？ | 当前state在训练batch中用训练标签；部署仅运行学生。若要改成推理期动态集成，需要重新设计不依赖测试标签的state。 |
| 论文的提升是多少，我们是多少？ | 论文表1ShuffleV2相对AVER(KD+FitNet)均值高1.56个百分点；我们原RL相对本地AVER低0.30。不能跨两套基线相减。 |
| 下一步如何连接自己的课题？ | 在公开RGB–红外检测数据上先建立单教师、静态多教师与轻量学生基线，再验证动态权重收益；当前分类实验只提供方法和诊断经验。 |
| 用了AI辅助吗？ | 按实际情况说明用于代码草拟、审计和测试设计；自己的工作应体现在核验逻辑、确认实验条件、解读证据和决定下一步。不要承诺没读懂的实现。 |

**10. 今晚前最值得亲自读的代码顺序（约30–45分钟）**

1. 先读原版 [train_loops.py:121](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_loops.py:121)：能指出AVER的两个除以教师数的位置，以及特征项乘5的位置。
2. 对照原版 [train_loops.py:38](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-annotated/train_loops.py:38) 与v1 [train_loops.py:55](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper/train_loops.py:55)：用自己的话解释BCE对全1与奖励加权权重和的区别。
3. 读v2 [train_loops.py:329](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/train_loops.py:329)：指出参数更新、post重新前向和pre使用旧输出三处。
4. 读 [rl_runtime.py:64](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/rl_runtime.py:64)：解释为什么不能只加一次前向而忽略BN/RNG。
5. 读 [models/policy.py:48](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2/models/policy.py:48)：分清四教师权重与三来源混合系数，说明dynamic=false仍有策略。
6. 读 [strict_train.py:67](/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-AVER-STRICT-AB/strict_train.py:67)：指出检查前100轮的原因是两组日程此时还相同。
7. 最后回到论文第4、5、8页：分别对应算法/回报、结果表、训练设置与动作融合。能指出“不一致在哪里”和“我们采取了什么解释”即可，不要背所有公式。

在Mac终端自行看diff（只读）：

```bash
cd /Users/monkey/paper/MTKD_RL/MTKD_RL_CODE
diff -u MTKD-RL-annotated/train_loops.py MTKD-RL-paper/train_loops.py
diff -u MTKD-RL-paper/train_loops.py MTKD-RL-paper-v2/train_loops.py
diff -u MTKD-RL-paper/models/util.py MTKD-RL-paper-v2/models/util.py
nl -ba MTKD-RL-paper-v2/train_loops.py | sed -n '284,346p'
```

`diff`发现差异时返回码1是正常行为。带完整新增/修改文件列表和原始diff的附件见同根目录 `MTKD_CODE_REVIEW_2026-12-04/`。

**11. 后续安排和汇报边界**

用户已提供status：`status: completed`、`prefix_verified_epochs: 100`，确认前100轮已记录状态及测试精度核验通过。这覆盖输入序列、轮前/轮后学生和适配器、优化器及已记录随机状态等，不代表保存了所有中间激活。现在可以讨论这一seed和严格设置下的日程差别：B比A的Best低0.25、Last低0.44个百分点；不能扩展为多seed显著性结论。两组均约78%，此次日程对照没有复现论文76.83%，不建议继续以追逐该数值为目的反复调整日程。

确定一个固定协议后，优先在同一v2入口比较uniform与policy，保持学生初始化、教师、数据随机流、日程和严格运行设置一致。当前已完成的历史AVER不能自动替代这个同入口控制。若要归因post时序，再做匹配的pre/post完整对照；不要同时更改agent学习率、熵约束和reward。

此后再选择是否做多seed与更多学生。若研究重点是多模态检测，应限制分类阶段的额外投入：把已确认差异与未解决问题写入复现说明，再开始RGB–红外检测基线，而不是无期限追逐论文单个数值。

严谨说法是“观察到、代码显示、在该设置下验证、尚待对照”；避免说“完全复现论文、修复必然提分、论文错误导致失败、GPU随机性解释全部差距、已经完成多模态检测”。

**证据范围**

本笔记依据：本地论文PDF；现有源码的实际比较；2026-12-01审计与测试记录；下载的A/B配置、源码快照和日志；用户提供的RL、短程探针及严格A/B终端输出。没有直接连接云端，也没有新增运行GPU训练。当前严格A/B状态仅截至用户最后提供的日志。旧 `PAPER_CHANGES.md` 或进度文档中的强断言如与本文冲突，应结合后续审计和实际代码核对。
