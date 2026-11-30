# MTKD-RL 项目进度与跨设备交接

更新时间：2026-11-30（Asia/Shanghai）

## 给新对话的说明

请先阅读本文档，再继续工作。当前目标不是重新调研或从头配置，而是：

1. 继续复现 CIFAR-100 上的 AVER 和原始 MTKD-RL；
2. 确认代码实现与论文公式的差异；
3. 在稳定复现的基础上进行算法改进；
4. 后续研究课题是“强化学习引导的多模态集合智能体知识蒸馏”，面向轨行区/交通复杂场景目标检测。

SSH 密码没有写入本文档，请从私有渠道获取，不要把密码提交到 Git。

## 2026-11-30 今日进展与核心结论

### 1. 原始 MTKD-RL seed 0 已完成

原始代码、`--dynamic`、240 epochs、seed 0 已完成：

```text
AVER best Top-1:      78.38%
MTKD-RL best Top-1:   78.08%
MTKD-RL - AVER:       -0.30 个百分点

AVER last Top-1:      78.09%
MTKD-RL last Top-1:   77.81%
MTKD-RL - AVER:       -0.28 个百分点

AVER best epoch:      210
MTKD-RL best epoch:   194
```

论文 MTKD-RL 参考值为 `78.39% ± 0.14%`。本次 RL best 为 78.08%，低约 0.31 个百分点；但本地 AVER 本身比论文 AVER 高约 1.55 个百分点。因此当前最重要的比较是同一代码、数据、硬件和协议下的 RL − AVER，而不是只看 RL 与论文绝对值的差。

当前 seed 0 的结论：

```text
原始代码 RL 没有超过本地 AVER。
当前结果只能称为“官方原始代码运行结果”，
不能称为“对论文 RL 语义的可靠复现”。
```

### 2. 为什么当前 RL 很像 AVER

`PolicyTrans` 的输出经过 softmax，因此每个样本的四教师权重和为 1：

```text
[w1, w2, w3, w4], sum(w) = 1
```

但 `train_agent()` 当前使用：

```python
action_label = torch.ones_like(agent_pred[0])
binary_cross_entropy(agent_pred, action_label, weight=reward)
```

对 softmax 输出使用全 1 标签时，理论最优解就是均匀分布：

```text
[0.25, 0.25, 0.25, 0.25]
```

末期日志也确实观测到接近均匀的四教师权重。这个实现更容易学习“平均使用教师”，而不是“奖励表现更好的教师”。

因此当前 `78.08%` 与 AVER `78.38%` 接近、甚至略低，与代码实现问题是一致的。

### 3. 已定位的主要实现问题

1. reward 不是按教师分别计算，当前把多个教师的加权 KL/feature loss 混成一个样本 reward；
2. 负 advantage 被 `clamp(min=0)` 截断；
3. agent 使用全 1 标签和 BCE，实际动作没有进入策略梯度目标；
4. 第一 epoch 的四教师权重全为 1，而 AVER 对教师损失做 `/M`，首轮损失尺度可能相差约 4 倍；
5. 默认 `agent_step=1000`，而一个 epoch 约 782 batch，因此 agent 实际只在 epoch 末更新；
6. `--ce-weight` 和 `--kd-weight` 已声明但没有进入损失；
7. `get_actions()` 没有在主训练路径中调用；
8. checkpoint 没有保存 agent、agent optimizer 和 feat_trans，不能完整续训 RL。

### 4. 当前建议

不要再继续盲目运行更多 seeds。下一阶段应：

1. 冻结并备份当前 AVER 和 RL 的 checkpoint、日志、启动参数、代码 diff；
2. 对 `train_agent()` 做 toy test：高 reward 教师权重必须上升，低 reward 教师权重必须下降；
3. 在独立代码版本中修复 reward、负 advantage、首轮尺度和 agent 更新；
4. 先跑 1 epoch 和 20～40 epoch 短程验证；
5. 确认权重不再趋向均匀后，再决定是否投入 240 epochs 和 3 seeds。

### 5. 已生成源码副本和代码文档

本地已生成独立副本，原 `MTKD-RL` 未修改：

```text
D:\code\MTKD_RL_CODE\MTKD_RL_CODE\MTKD-RL-annotated
```

副本包含：

```text
26 个源代码/配置文件
24 个 Python 文件
4183 行 Python 代码
```

副本源码与原项目逐文件校验一致，排除了 `.git`、`__pycache__`、`.vscode` 和 `.DS_Store`。

代码文档：

```text
MTKD-RL-annotated/START_HERE.md
MTKD-RL-annotated/01_CODE_MAP.md
MTKD-RL-annotated/02_CORE_LINE_BY_LINE.md
MTKD-RL-annotated/03_MODELS.md
MTKD-RL-annotated/04_DATA_LOSS_AND_UTILS.md
MTKD-RL-annotated/05_RUNBOOK_AND_PITFALLS.md
```

### 6. 推荐的代码阅读顺序

不需要先通读约 4000 行源码。先理解以下核心约 1000 行：

1. `train_student_rl.py`：教师加载、agent/TransFeat 构造、主训练入口；
2. `train_loops.get_agent_state()`：state 的五部分；
3. `train_loops.train()`：学生加权蒸馏和 episode history；
4. `train_loops.train_agent()`：agent 更新；
5. `models/policy.py`：两个 softmax head 和 dynamic 融合；
6. `train_loops.train_avg()`：AVER 对照；
7. `utils.DistillKL()`、特征损失和 `TransFeat`；
8. 任选一个 backbone，只理解统一接口。

暂时跳过高重复的 backbone 层构造和未被主入口调用的历史代码。

### 7. 核心数据流

```text
CIFAR image [B,3,32,32]
    ├─> teacher m
    │     ├─> logits [B,100]
    │     ├─> teacher_embeddings[-1] [B,D_m]
    │     └─> teacher_features[-2] [B,C_m,H_m,W_m]
    └─> student
          ├─> logits [B,100]
          └─> features[-2] -> TransFeat -> M 个学生特征图

每个教师 state:
[cosine, student-teacher KL, teacher CE, teacher embedding, teacher logits]

PolicyTrans:
logits_weights [B,M]
feature_weights [B,M]

学生损失:
CE + Σ_m w_logit[m] * KL(student, teacher_m)
   + feat_weight * Σ_m w_feature[m] * FeatureLoss(student, teacher_m)
```

## 已创建：MTKD-RL-paper（按论文公式的独立版本）

已从原 `MTKD-RL` 复制出新目录：

```text
D:\code\MTKD_RL_CODE\MTKD_RL_CODE\MTKD-RL-paper
```

该副本只修改 RL 实现，原教师加载和训练入口不变。核心修改：

```text
reward：每个教师一个 reward [B,M]，符合论文式 (6)
归一化：教师间 minmax 减均值，符合论文式 (8)，不再 batch 标准化和截断
agent 更新：reward 加权策略输出梯度，符合论文式 (7)，不再全 1 BCE
首轮权重：1/M，与 AVER 一致
学生损失：ce_weight/kd_weight/feat_weight 实际生效
checkpoint：新增 agent、agent_optimizer、feat_trans
```

新增文件：

```text
MTKD-RL-paper/PAPER_CHANGES.md
MTKD-RL-paper/tests/test_agent_update.py
```

本地单元测试：

```text
all paper RL unit tests passed
```

测试确认：

```text
归一化保持教师 reward 顺序；
负 advantage 被保留；
高 reward 教师权重上升；
低 reward 教师权重下降；
首轮 1/M 权重和为 1。
```

远端建议运行顺序：

1. 上传 `MTKD-RL-paper` 到 `/root/autodl-tmp/mtkd/`；
2. 先跑 1 epoch smoke test；
3. 确认教师权重不再恒为 `[0.25,0.25,0.25,0.25]`；
4. 确认 agent loss 和 checkpoint 正常；
5. 再决定是否运行 240 epochs 和 3 seeds。

新的运行命令使用：

```bash
--checkpoint-dir /root/autodl-tmp/mtkd/checkpoints/student_rl_paper
--trial paper_seed0
```

在完成完整 240 epochs 前，不要修改原 `MTKD-RL` 的已有 baseline。

## 本地与远端环境

### 本地工作区

```text
D:\code\MTKD_RL_CODE\MTKD_RL_CODE
```

原项目目录：

```text
D:\code\MTKD_RL_CODE\MTKD_RL_CODE\MTKD-RL
```

下载的论文：

```text
D:\code\MTKD_RL_CODE\MTKD_RL_CODE\tmp\pdfs\MTKD-RL-arxiv-2502.18510.pdf
```

本地仓库当前仅有一些未跟踪文件，包括 `.vscode/` 和 `__pycache__/`。核心代码没有在本地做算法修改。

### AutoDL 远端环境

```text
GPU：NVIDIA GeForce RTX 4090D，24 GB
系统：Ubuntu 22.04
Python：3.10
PyTorch：2.1.2+cu118
CPU：16～18 核
内存：约 60～62 GB
数据盘：/root/autodl-tmp，50 GB
价格：约 1.88 元/小时；数据盘约 0.33 元/天
```

远端目录：

```text
/root/autodl-tmp/mtkd/MTKD-RL
/root/autodl-tmp/mtkd/data
/root/autodl-tmp/mtkd/checkpoints
/root/autodl-tmp/mtkd/logs
```

CIFAR-100 已从 AutoDL 公共目录解压到：

```text
/root/autodl-tmp/mtkd/data/cifar-100-python
```

代码目录已通过 GitHub clone 或上传获得。当前环境补装了：

```text
einops 0.8.2
```

没有直接安装完整 `requirements.txt`，避免其固定版本覆盖 PyTorch 2.1.2。

## 已完成：四个教师训练

正式教师 checkpoint 根目录：

```text
/root/autodl-tmp/mtkd/checkpoints/official_teachers/teachers/models
```

四个教师均训练 240 epochs，建议的参考精度与实际精度如下：

| 教师 | 实际 Top-1 | 实际 Top-5 | 实际 Loss | 最佳 epoch | 论文 Top-1 |
|---|---:|---:|---:|---:|---:|
| RegNetY-400MF | 79.20 | 95.15 | 0.8200 | 186 | 78.87 |
| RegNetX-400MF | 78.78 | 94.89 | 0.9000 | 232 | 79.15 |
| ResNet-32x4 | 79.09 | 94.73 | 0.8800 | 218 | 79.59 |
| WRN-28-4 | 79.16 | 94.48 | 0.8900 | 194 | 79.37 |

四个教师与论文的绝对偏差均不超过约 0.5 个百分点，可以继续学生蒸馏实验。

正式 checkpoint 路径：

```text
/root/autodl-tmp/mtkd/checkpoints/official_teachers/teachers/models/RegNetY_400MF_cifar100_lr_0.05_decay_0.0005_trial_official/RegNetY_400MF_best.pth
/root/autodl-tmp/mtkd/checkpoints/official_teachers/teachers/models/RegNetX_400MF_cifar100_lr_0.05_decay_0.0005_trial_official/RegNetX_400MF_best.pth
/root/autodl-tmp/mtkd/checkpoints/official_teachers/teachers/models/resnet32x4_cifar100_lr_0.05_decay_0.0005_trial_official/resnet32x4_best.pth
/root/autodl-tmp/mtkd/checkpoints/official_teachers/teachers/models/wrn_28_4_cifar100_lr_0.05_decay_0.0005_trial_official/wrn_28_4_best.pth
```

远端 `setting.py` 已改为上述四个路径，并已执行路径检查：

```text
RegNetY_400MF True
RegNetX_400MF True
resnet32x4 True
wrn_28_4 True
```

## 已完成：学生 AVER 1 epoch smoke test

使用的配置：

```text
student: ShuffleV2
teachers:
  RegNetY_400MF
  RegNetX_400MF
  resnet32x4
  wrn_28_4
batch size: 64
epochs: 1
seed: 0
feature KD: MSE
```

日志中的教师精度：

```text
Teacher accuracy: [79.21, 78.76, 79.09, 79.17]
```

1 epoch 结果：

```text
Duration: 42.235 秒
Train Loss: 18.31954
Train CLS Loss: 3.91831
Train KD Loss: 10.96257
Train Feature Loss: 3.43867
Train Top-1: 9.17%
Test Loss: 3.74706
Test Top-1: 15.03%
Test Top-5: 42.60%
```

smoke test 输出目录：

```text
/root/autodl-tmp/mtkd/checkpoints/student_avg_smoke/
ShuffleV2_cifar100_rl_avg_smoke_4_RegNetY_400MF_RegNetX_400MF_resnet32x4_wrn_28_423-11-2026_18-28-18/
```

该目录包含：

```text
ShuffleV2.pth.tar
ShuffleV2_best.pth.tar
同名 .txt 日志
```

smoke test 只用于验证流程，不用于正式结果。

## 已完成：正式 AVER（240 epochs，seed 0）

训练盘结束时间约为 2026-11-23 21:41，最终结果：

```text
Student: ShuffleV2
Teachers: RegNetY_400MF / RegNetX_400MF / resnet32x4 / wrn_28_4
Epochs: 240
Seed: 0
Last-epoch Top-1: 78.09%
Last-epoch Top-5: 95.00%
Best-checkpoint Top-1: 78.38%
Best-checkpoint Top-5: 95.08%
Last checkpoint human epoch: 240
Best checkpoint human epoch: 210
```

最佳 checkpoint：

```text
/root/autodl-tmp/mtkd/checkpoints/student_avg_full/
ShuffleV2_cifar100_rl_avg_seed0_4_RegNetY_400MF_RegNetX_400MF_resnet32x4_wrn_28_4
23-11-2026_18-31-48/ShuffleV2_best.pth.tar
```

论文 AVER(KD+FitNet) 参考值为 `76.83% ± 0.34%`。本次结果高约 1.55 个百分点，高于论文公开的标准差，因此暂时标记为“待核验的复现结果”，不要直接当作同协议 SOTA。

last 模型为 78.09%，best 模型为 78.38%，两者相差约 0.29%。最佳模型出现在 human epoch 210，说明存在一定的每轮 test 选模型效应，但 0.29 的差值不足以单独解释与论文相差约 1.55 的问题。后续应优先在完全相同的本地数据与代码协议下比较 AVER 和原始 MTKD-RL 的性能差，而不是只比较论文绝对值。

需要核验：

- 最佳 checkpoint 所在 epoch；
- last checkpoint 与 best checkpoint 的真实精度差异；
- `train_student_avg.py` 每轮使用 CIFAR-100 test 集选最优模型造成的模型选择泄漏；
- 后续改进实验是否应改用训练集内验证集，并只在最终实验测试一次 test。

## 已完成：原始 MTKD-RL（240 epochs，seed 0）

本次结果依据用户提供的 AutoDL 终端输出、checkpoint 元数据和训练日志记录。正式训练已完成，并已自动重载最佳模型复测；结束时间（日志时间）为 **2026-11-29 21:41:20**。

运行配置：

```text
Script: train_student_rl.py
Student: ShuffleV2
Teachers: RegNetY_400MF / RegNetX_400MF / resnet32x4 / wrn_28_4
Dynamic: True (--dynamic)
Batch size: 64
Epochs: 240
Seed: 0
Trial: rl_seed0
Dist backend: nccl
World size: 1
Rank: 0
```

实验目录（目录名末尾直接拼接运行时间，无额外分隔符）：

```text
/root/autodl-tmp/mtkd/checkpoints/student_rl_full/ShuffleV2_cifar100_rl_rl_seed0_4_RegNetY_400MF_RegNetX_400MF_resnet32x4_wrn_28_429-11-2026_18-19-07
```

该目录中的文件：

```text
ShuffleV2.pth.tar
ShuffleV2_best.pth.tar
ShuffleV2_cifar100_rl_rl_seed0_4_RegNetY_400MF_RegNetX_400MF_resnet32x4_wrn_28_429-11-2026_18-19-07.txt
```

最终结果：

```text
Last-epoch Top-1: 77.81%
Last-epoch Test CLS Loss: 1.00155
Best-checkpoint Top-1 (reloaded and evaluated): 78.08%
Best-checkpoint Test CLS Loss (reloaded and evaluated): 0.99447
Last completed human epoch: 240 (log epoch: 239)
Best checkpoint human epoch: 194 (previously read checkpoint epoch: 193)
Final-epoch agent Loss: 0.947011
Final-epoch Duration (training portion): 47.507 seconds
```

最后一轮和最佳模型的最终 Top-5 尚未提供，待补录。此前第 235 轮的 Top-1 77.96%、Top-5 94.66% 仅为中间结果，不作为完整 240 轮的 last 指标。

完成依据：

```text
2026-11-29,21:41:18 | INFO | Test epoch:239  Test_loss_cls:1.00155
Test top-1 accuracy: 77.81
2026-11-29,21:41:18 | INFO | Evaluate the best model:
2026-11-29,21:41:20 | INFO | Test epoch:239  Test_loss_cls:0.99447
Test top-1 accuracy: 78.08
2026-11-29,21:41:20 | INFO | Test top-1 best_accuracy: 78.08
```

这里两次 `Test epoch:239` 分别是最后一轮测试和重载最佳模型后的测试，不代表最佳模型出现在第 240 轮。最佳 epoch 193 来自此前读取的最佳 checkpoint 元数据；最终 best 精度与此前一致，后续可再次读取最终 checkpoint 确认该元数据。

### 与 AVER 的同配置 seed 0 结果对比

| 指标 | AVER | 原始 MTKD-RL | RL - AVER |
|---|---:|---:|---:|
| Last Top-1 | 78.09% | 77.81% | -0.28 个百分点 |
| Best Top-1 | 78.38% | 78.08% | -0.30 个百分点 |
| Best human epoch | 210 | 194 | — |

本次原始代码 RL 在 seed 0 下没有超过本地 AVER 基线。论文 MTKD-RL 参考值为 `78.39% ± 0.14%`，本次 best 低 0.31 个百分点；但本地 AVER 本身高于论文参考值，因此后续优先比较相同本地协议下的方法差异。当前两种方法各只有一个 seed，尚不能据此判断多次运行的平均效果或统计显著性。

末期抽样日志中的四教师权重接近 `[0.25, 0.25, 0.25, 0.25]`，并有有限数值的 agent loss。该现象值得进一步检查，但不能仅凭少量日志认定整个训练期间策略始终等权、reward 正常或 agent 已有效学习。

### 当前 RL 基线结果的关键判读

本次结果与代码实现风险是一致的：

- `PolicyTrans` 的两个输出头使用 softmax，每个样本的教师权重和为 1；
- `train_agent()` 却把全部标签设为 1 并最小化 BCE；
- 对 softmax 输出使用全 1 标签时，其理论最小值就是均匀分布 `[1/M, ..., 1/M]`；
- 因此当前 agent 更新会在高 reward 样本上进一步把策略推向均匀权重；
- 最终观测到接近 `[0.25, 0.25, 0.25, 0.25]`，以及 RL 与 AVER 几乎相同、甚至略低，能够由这一实现缺陷解释。

所以当前结果应定义为“官方原始代码在当前环境下的 seed 0 运行结果”，而不能视为对论文 RL 语义的可靠验证。

下一项工作不应是继续大规模跑 seeds，而应先：

1. 冻结当前 AVER、RL 的 checkpoint、日志和代码版本；
2. 对 `train_agent()` 做 toy test，验证高 reward 教师权重确实上升、低 reward 教师权重下降；
3. 在独立代码分支中修复 reward 粒度、负 advantage 截断、首轮 1/M 尺度和 agent 更新公式；
4. 用短程训练验证 RL 权重不再趋向均匀；
5. 修复版本只有通过上述测试后，才重新投入 240 epoch 或 3 seeds。

本次暂按“原始代码 RL 基线”归档；远端是否存在算法修改、代码与论文公式的差异，仍需结合 Git diff 和实际源码确认。尚未确认已完成 checkpoint、日志和代码备份。

## 当前进度

截至本文档更新时间，已经确认：

- CIFAR-100 数据正常；
- 四个教师 checkpoint 正常；
- `setting.py` 教师路径全部正确；
- 1 epoch AVER 流程正常；
- 4090D 上 AVER 约 42～46 秒/epoch，RL 末期训练部分约 47～48 秒/epoch（另有 agent 更新和测试时间）；
- 正式 AVER 240 epochs、seed 0 已完成，last Top-1 为 78.09%，best Top-1 为 78.38%；
- 原始 MTKD-RL 240 epochs、seed 0 已完成，last Top-1 为 77.81%，best Top-1 为 78.08%，最佳模型已重载复测；
- 该 seed 下 RL 的 best 和 last 分别比 AVER 低 0.30、0.28 个百分点。

下一步先保存当前基线和代码版本，核对远端 agent/reward 实现及两种方法的训练协议，再安排独立版本修复、小规模正确性测试和相同 seeds 的重复实验。无需重跑已完成的教师和这两项 seed 0 实验。

## 已完成实验的复核命令

查看最佳 checkpoint 的保存 epoch：

```bash
cd /root/autodl-tmp/mtkd/MTKD-RL

python - <<'PY'
import glob
import torch

root = "/root/autodl-tmp/mtkd/checkpoints/student_avg_full"
for path in sorted(glob.glob(root + "/**/ShuffleV2*.pth.tar", recursive=True)):
    state = torch.load(path, map_location="cpu")
    print(path)
    print("  epoch:", state.get("epoch"))
    print("  saved acc:", state.get("acc"))
PY
```

独立重新测试 best 和 last checkpoint 的脚本见后续对话。训练脚本末尾已经自动重载 `ShuffleV2_best.pth.tar` 并报告过一次测试结果。

## 原始 MTKD-RL 运行命令（留档，正式 seed 0 已完成）

以下命令保留用于记录配置，不是当前待执行任务。正式 240 epochs、seed 0 已完成；RL 1 epoch smoke test 是否单独执行过，当前记录尚未确认。

原计划的 1 epoch smoke test 命令：

```bash
screen -S rl-smoke

cd /root/autodl-tmp/mtkd/MTKD-RL

python train_student_rl.py \
  --data /root/autodl-tmp/mtkd/data \
  --arch ShuffleV2 \
  --dynamic \
  --checkpoint-dir /root/autodl-tmp/mtkd/checkpoints/student_rl_smoke \
  --teacher-name-list RegNetY_400MF RegNetX_400MF resnet32x4 wrn_28_4 \
  --batch-size 64 \
  --epochs 1 \
  --trial rl_smoke \
  --seed 0 \
  --dist-backend nccl \
  --world-size 1 \
  --rank 0
```

检查：

- 教师权重不是 NaN；
- agent loss 正常；
- reward 不全为零；
- agent 在 epoch 末正常更新；
- 显存没有持续增长。

本次正式 240 epochs、seed 0 使用的命令（已完成）：

```bash
python train_student_rl.py \
  --data /root/autodl-tmp/mtkd/data \
  --arch ShuffleV2 \
  --dynamic \
  --checkpoint-dir /root/autodl-tmp/mtkd/checkpoints/student_rl_full \
  --teacher-name-list RegNetY_400MF RegNetX_400MF resnet32x4 wrn_28_4 \
  --batch-size 64 \
  --epochs 240 \
  --trial rl_seed0 \
  --seed 0 \
  --dist-backend nccl \
  --world-size 1 \
  --rank 0
```

论文参考：

```text
ShuffleV2 + MTKD-RL: 78.39% ± 0.14%
```

## 下一步：基线归档与实现核验

1. 备份 AVER 和 RL 的 best、last checkpoint、日志、启动参数及当前代码版本。
2. 读取最终 RL checkpoint，确认 last 保存 epoch 为 239、best 保存 epoch；补录最终 Top-5。
3. 检查远端 Git 状态和 diff，确认本次训练代码；核对下列 reward、归一化、agent 更新及首轮损失尺度问题，同时核对 AVER/RL 的其他训练设置。
4. 统计整个训练过程中的教师权重变化及 reward，判断末期接近等权的原因，避免仅凭抽样日志下结论。
5. 在保留原始基线的前提下，于独立版本修复并做 toy test 和短程训练，再开展正式改进实验。
6. 后续为 AVER、原始 RL 及改进方法使用匹配的 seeds（如补 seed 1、2），报告均值和标准差；比较时统一模型选择与评估协议。

远端只读核验命令（输出尚未回传）：

```bash
cd /root/autodl-tmp/mtkd/MTKD-RL

git status --short
git diff -- train_loops.py train_student_rl.py train_student_avg.py setting.py

grep -n -C 4 -E \
  'normalized_reward|binary_cross_entropy|action_label|def train_agent|agent_step' \
  train_loops.py train_student_rl.py
```

## 当前代码中需要核对的实现问题

以下为此前根据论文公式和代码检查记录的问题；本次 seed 0 正式 RL 已完成，仍需核对远端实际训练版本是否保留这些实现。修改前先保存原始版本，避免覆盖已完成实验的基线代码。

### 1. reward 与论文定义不一致

论文为每个教师定义样本级 reward：

```text
R_i^m =
    -student_CE_i
    - alpha * KL(student_i, teacher_m_i)
    - beta * FeatureLoss(student_i, teacher_m_i)
```

当前 `train_loops.py` 计算的是加权后的所有教师 KL/特征的混合损失，并在 batch 内做标准化。

### 2. normalized reward 被截断

当前代码：

```python
normalized_reward = torch.clamp(normalized_reward, min=0, max=1)
```

论文公式保留负 advantage。截断会消除“降低某个教师权重”的梯度。

### 3. agent 更新不是论文式策略梯度

当前 `train_agent()` 把标签设为全 1，并使用 BCE：

```python
action_label = torch.ones_like(agent_pred[0])
binary_cross_entropy(agent_pred, action_label, weight=reward)
```

这不是论文式 (7) 的策略梯度。应先保存原始版本，再做单元测试：

- 教师 reward 更高时，其权重应向增大方向更新；
- 教师 reward 更低时，其权重应向减小方向更新；
- 实际 action 必须进入 agent objective。

### 4. 首轮等权损失尺度不一致

第一 epoch 将权重设为全 1，而 AVER 代码将教师损失除以教师数。两者 KD/特征损失的尺度可能相差约 4 倍。

需要在以下方案中保持一致：

- 权重使用 `1/M`；
- 或保持全 1，但相应调整 `alpha/beta`。

### 5. agent 更新频率

默认 `agent_step=1000`，CIFAR-100 每 epoch 约 782 个 batch，因此 agent 实际在 epoch 末更新一次。先保持原始行为，之后再单独实验不同更新频率。

### 6. 未使用的参数

`--ce-weight` 和 `--kd-weight` 已声明但没有参与总损失。`get_actions()` 也没有被主训练路径调用。

## 推荐改进顺序

不要一开始增加复杂 backbone。建议先做实现正确性和稳定性：

1. 按论文修复 reward、归一化和 agent 更新；
2. 做 toy test 验证教师权重随 reward 正确变化；
3. 对教师状态增加 LayerNorm 或统一投影；
4. 增加基于滑动平均 reward 的 advantage；
5. 增加教师权重熵正则，防止权重塌缩；
6. 分别消融每项改动。

更有区分度的研究方向：

```text
教师池数量与顺序自适应的排列不变 MTKD-RL
```

当前策略网络输入维度和教师数量、顺序绑定。可以尝试：

- 每个教师独立编码；
- DeepSets 或 cross-teacher attention；
- 一个 agent 支持 2～5 个教师；
- 测试未见过的教师组合；
- 测试教师缺失、增加弱教师、打乱顺序。

这个方向可能比单纯将 PG 换成 SAC 更有新意。已有 2026 SSRN 预印本提出 SAC + 分层教师权重，因此“只换 SAC”创新不足。

## 新课题：轨行区多模态集合检测蒸馏

导师给出的课题：

```text
强化学习引导的多模态集合智能体知识蒸馏
```

目标场景是轨行区昼夜、雨雪雾霾、隧道遮挡等复杂环境。设想是：

```text
RGB / 红外 / 毫米波雷达
    -> 异构检测教师集合
    -> RL 动态教师/模态权重
    -> 分层特征与检测头知识蒸馏
    -> 单个轻量化边缘检测学生
```

### 课题必须先决定的两个问题

1. 做 2D RGB-IR 检测，还是 Camera-Radar BEV/3D 检测；
2. 学生推理时只使用哪种模态，教师和 RL 策略只出现在训练阶段。

不要直接混用 FLIR/KAIST 与雷达数据。FLIR/KAIST 主要是 RGB-Thermal，通常没有毫米波雷达。轨行区可以优先考虑 OSDaR23 和自建数据。

### DQN 动作空间问题

标准 DQN 只能处理离散动作，不能直接输出四个教师的连续权重。

如果保留层次方案，建议：

```text
高层 DQN：选择可见光优先、红外优先或均衡模式
低层 SAC/DDPG：输出连续教师权重
```

### reward 设计问题

mAP 不是天然可分解的逐样本指标。建议用 episode/批级 reward：

```text
当前 batch mAP 提升
+ 关键障碍物召回提升
- 推理延迟惩罚
- 教师/模态权重不稳定惩罚
```

样本级部分可使用 CE、KL、GIoU、box regression 和置信度误差。

## 真实论文阅读与下载清单

导师给出的 5 个英文题名没有检索到可靠 DOI/正式论文记录，不能直接作为参考文献。应先向导师确认是否为课题申报书中的暂定名称。

### 方法与创新空白

1. MTKD-RL  
   AAAI 2025  
   https://arxiv.org/pdf/2502.18510

2. Re-MTKD  
   AAAI 2025  
   https://arxiv.org/pdf/2504.05224

3. CrossKD  
   CVPR 2024  
   https://arxiv.org/pdf/2306.11369

4. RCBEVDet  
   CVPR 2024  
   https://arxiv.org/pdf/2403.16440

5. CCF: Complementary Collaborative Fusion for Domain Generalized Multi-Modal 3D Object Detection  
   CVPR 2026  
   https://arxiv.org/pdf/2603.23276

6. DGFusion: Dual-guided Fusion for Robust Multi-Modal 3D Object Detection  
   IEEE TCSVT 2025  
   https://arxiv.org/pdf/2511.10035  
   DOI: https://doi.org/10.1109/TCSVT.2025.3628019

7. Robo3D  
   ICCV 2023  
   https://arxiv.org/pdf/2303.17597

### 轨行区数据与工程

8. OSDaR23: Open Sensor Data for Rail 2023  
   ICRAE 2023  
   https://arxiv.org/pdf/2305.03001  
   DOI: https://doi.org/10.1109/ICRAE59816.2023.10458449

9. LiDAR-Camera Joint Obstacle Detection Algorithm for Railway Track Area  
   Expert Systems with Applications 2025  
   DOI: https://doi.org/10.1016/j.eswa.2025.127089  
   需要通过学校 ScienceDirect/Elsevier 权限访问。

10. An Onboard Multimodal Sparse Perception Framework for Railway Intrusion Detection  
    IEEE Sensors Journal 2026  
    DOI: https://doi.org/10.1109/JSEN.2026.3708154  
    需要通过学校 IEEE Xplore 权限访问。

11. Railway-CLIP: A multimodal model for abnormal object detection in high-speed railway  
    High-speed Railway 2025  
    DOI: https://doi.org/10.1016/j.hspr.2025.06.001

### 方案设计

12. MMDistill: Multi-Modal BEV Distillation Framework for Multi-View 3D Object Detection  
    CMC 2024  
    https://cdn.techscience.press/files/cmc/2024/TSP_CMC-81-3/TSP_CMC_58238/TSP_CMC_58238.pdf

13. Bridging Cross-Modal Sparsity via Adaptive Pillar Propagation and Hierarchical Multi-Granularity Feature Distillation for 3D Object Detection  
    Neurocomputing 2026  
    https://doi.org/10.1016/j.neucom.2025.132195  
    SSRN 预印本：https://doi.org/10.2139/ssrn.5390800

建议阅读顺序：1～5 用于判断现有方法和创新空白；6～9 用于设计方案；10～13 用于轨行区数据和工程落地。

## AutoDL 常用操作

查看 screen：

```bash
screen -ls
```

恢复会话：

```bash
screen -r avg-full
```

从 screen 退出但不终止任务：

```text
Ctrl+A，然后按 D
```

查看 GPU：

```bash
nvidia-smi
```

查看磁盘：

```bash
df -h
```

当前 50 GB 数据盘足够 CIFAR-100、四个教师、学生 checkpoint 和日志。完整 ImageNet 不够，需要扩容到至少 300～500 GB。

## 预算参考

按 1.88 元/小时：

| 阶段 | 预计费用 |
|---|---:|
| 四个教师训练 | 14～17 元 |
| AVER + 原始 MTKD-RL 各 1 seed | 25～35 元 |
| ShuffleV2 两种方法各 3 seeds | 50～70 元 |
| 4 学生、3 seeds 的基础论文实验 | 200～300 元 |
| 包含改进、消融和少量 ImageNet | 400～600 元 |

需要预留 20%～30% 的调试和重复训练预算。

## 防止重复劳动

新对话继续时请先检查以下事实：

1. 正式 AVER 240 epochs、seed 0 已完成（best 78.38%，last 78.09%）；
2. 原始 MTKD-RL 240 epochs、seed 0 已完成（best 78.08%，last 77.81%），不要重复启动；
3. 当前 `setting.py` 是否仍指向四个 official 教师；
4. 是否已经对 `train_loops.py` 做修改；
5. 若已修改，先找到原始备份或 Git diff；
6. 不要重复训练已经确认正常的四个教师；
7. 当前 RL 未超过 AVER，先不要继续跑新的 seeds，优先做实现审计和 toy test；
8. 阅读源码副本时先从 `MTKD-RL-annotated/START_HERE.md` 开始。

推荐检查命令：

```bash
find /root/autodl-tmp/mtkd/checkpoints -maxdepth 2 -type d | sort
screen -ls
git status --short
```
