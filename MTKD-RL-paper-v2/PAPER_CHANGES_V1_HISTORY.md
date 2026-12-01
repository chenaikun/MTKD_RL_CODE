> 历史记录：本文是 v1 创建时的说明，部分判断已经修正。v2 当前定义和运行方式请看 PAPER_CHANGES.md 与 UPLOAD_AND_RUN.md。

# MTKD-RL-paper：按论文公式的独立训练版本

本目录从 `../MTKD-RL` 复制而来，只修改 RL 实现，保留原训练入口和教师加载方式。

## 修改内容

### 1. `train_loops.py`

#### reward

从“所有教师加权损失合成一个样本 reward”，改为论文式 (6)：

```text
R(i,m) = -[
    ce_weight * student_CE(i)
  + kd_weight * KL(student(i), teacher_m(i))
  + feat_weight * FeatureLoss(student(i), teacher_m(i))
]
```

每个 batch 保存：

```text
agent_rewards: [B, M]
```

#### reward 归一化

新增 `normalize_rewards()`，实现论文式 (8)：

```text
advantage(i,m)
  = minmax(R(i,m) over teachers)
  - mean(R(i,k), k=1..M)
```

不再使用：

- batch 内标准化；
- `torch.clamp(min=0,max=1)`。

负 advantage 被保留，用于降低低 reward 教师的权重。

#### agent 更新

`train_agent()` 不再使用全 1 标签和 BCE。新的目标为：

```text
loss_logits = -mean_m(advantage_m * logit_weight_m)
loss_feature = -mean_m(advantage_m * feature_weight_m)
loss = loss_logits + loss_feature
```

这对应论文式 (7) 的 reward 加权策略更新：

```text
θ ← θ - η * Σ_m advantage_m * ∇θ weight_m
```

同时使用真实保存的 logits action 和 feature action。

#### 首轮等权

第一 epoch 的教师权重从：

```text
[1, 1, 1, 1]
```

改为：

```text
[1/M, 1/M, 1/M, 1/M]
```

使第一轮 student 目标与 AVER 保持一致。

#### 学生总损失

从：

```text
CE + KD + Feature
```

改为：

```text
ce_weight * CE + kd_weight * KD + Feature
```

默认值仍为：

```text
ce_weight=1
kd_weight=1
feat_weight=5
```

因此默认结果不会因权重参数被忽略而改变。

### 2. `train_student_rl.py`

学生 checkpoint 新增：

```text
agent
agent_optimizer
feat_trans
```

这样可以保留策略网络和特征转换器。该版本尚未实现完整的 agent/feat_trans resume 逻辑，后续训练中如果需要中断恢复，应再补加载代码。

## 单元测试

运行：

```bash
cd MTKD-RL-paper
python tests/test_agent_update.py
```

测试内容：

1. 教师 reward 顺序在归一化后保持；
2. 负 advantage 不被截断；
3. 高 reward 教师权重上升；
4. 低 reward 教师权重下降；
5. 首轮 1/M 权重和为 1。

本地验证结果：

```text
all paper RL unit tests passed
```

## 运行方式

与原始入口相同：

```bash
cd /root/autodl-tmp/mtkd/MTKD-RL-paper

python train_student_rl.py \
  --data /root/autodl-tmp/mtkd/data \
  --arch ShuffleV2 \
  --dynamic \
  --checkpoint-dir /root/autodl-tmp/mtkd/checkpoints/student_rl_paper \
  --teacher-name-list RegNetY_400MF RegNetX_400MF resnet32x4 wrn_28_4 \
  --batch-size 64 \
  --epochs 240 \
  --trial paper_seed0 \
  --seed 0 \
  --dist-backend nccl \
  --world-size 1 \
  --rank 0
```

建议先跑 1 epoch：

```bash
--epochs 1 --trial paper_smoke --checkpoint-dir /root/autodl-tmp/mtkd/checkpoints/student_rl_paper_smoke
```

观察：

- agent loss 有限；
- 教师权重不再恒为 `[0.25,0.25,0.25,0.25]`；
- 教师权重随样本变化；
- 负 advantage 被保留；
- checkpoint 包含 agent 和 feat_trans。

## 与原版本的差异

| 项 | MTKD-RL | MTKD-RL-paper |
|---|---|---|
| reward 粒度 | 一个样本一个混合 reward | 每个教师一个 reward |
| reward 归一化 | batch 内标准化并截断 | 教师间 minmax 减均值 |
| agent 更新 | 全 1 BCE | reward 加权策略输出 |
| 首轮权重 | 全 1 | 1/M |
| agent checkpoint | 不保存 | 保存 |

## 尚未解决的问题

1. 论文式 (8) 的“减去均值”按原文实现为减去原始 reward 均值，因此归一化后的 advantage 不一定均值为 0；
2. 论文式 (7) 是直接 reward 加权输出梯度，不是标准 REINFORCE；本目录按论文公式实现；
3. agent、feat_trans 的完整 resume 尚未实现；
4. 仍使用 CIFAR-100 test 集作为每个 epoch 的验证集，后续改进实验建议改用训练集内验证集；
5. 后续可继续加入状态归一化、reward baseline、熵正则和排列不变教师池。

