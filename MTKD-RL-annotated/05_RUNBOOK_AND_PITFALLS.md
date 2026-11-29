# 运行、测试与代码风险

## 1. 推荐运行顺序

```text
准备 CIFAR-100
  -> setting.py 指向教师 checkpoint
  -> 1 epoch AVER smoke test
  -> 240 epoch AVER
  -> 1 epoch MTKD-RL smoke test
  -> 240 epoch MTKD-RL
  -> 3 seeds 复现
  -> 修正 RL 实现并做单元测试
  -> 改进与消融
```

不要同时修改数据增强、网络结构和 agent 更新后再比较结果。

## 2. 环境

当前远端环境：

```text
RTX 4090D 24 GB
PyTorch 2.1.2+cu118
Python 3.10
CUDA available = True
```

最小检查：

```bash
python - <<'PY'
import torch, torchvision
print(torch.__version__, torchvision.__version__)
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
PY
```

不要盲目执行完整 `pip install -r requirements.txt`，因为它会固定旧版 PyTorch 并安装无关的大型依赖。

## 3. 教师训练

```bash
python train_baseline.py \
  --model RegNetY_400MF \
  --dataset cifar100 \
  --data-folder /root/autodl-tmp/mtkd/data \
  --checkpoint-dir /root/autodl-tmp/mtkd/checkpoints/official_teachers \
  --batch_size 64 \
  --epochs 240 \
  --print-freq 200 \
  --save_freq 40 \
  --trial official
```

模型名必须存在于 `models.model_dict`。

训练输出大致为：

```text
<checkpoint-root>/teachers/models/<run-name>/<model>_best.pth
<checkpoint-root>/teachers/models/<run-name>/log.txt
<checkpoint-root>/teachers/models/<run-name>/test_best_metrics.json
```

## 4. AVER 训练

```bash
python train_student_avg.py \
  --data /root/autodl-tmp/mtkd/data \
  --arch ShuffleV2 \
  --checkpoint-dir /root/autodl-tmp/mtkd/checkpoints/student_avg_full \
  --teacher-name-list RegNetY_400MF RegNetX_400MF resnet32x4 wrn_28_4 \
  --batch-size 64 \
  --epochs 240 \
  --trial avg_seed0 \
  --seed 0 \
  --dist-backend nccl \
  --world-size 1 \
  --rank 0
```

训练结束会保存：

```text
ShuffleV2.pth.tar
ShuffleV2_best.pth.tar
对应的 .txt 日志
```

`ShuffleV2.pth.tar` 是最后 epoch 模型；`ShuffleV2_best.pth.tar` 是测试精度最高时复制出的模型。

## 5. MTKD-RL 训练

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

第一个 epoch 的 action 固定为 `[1,1,1,1]`，这是代码设计，不代表 agent 失效。epoch 末应该出现：

```text
Epoch:0, agent Loss:...
```

## 6. 独立测试学生 checkpoint

### 6.1 先看训练脚本的自动测试

两个学生入口在训练结束后都会重新加载 best 模型并再测试一次，因此日志最后通常已有最终结果。

查看：

```bash
find /root/autodl-tmp/mtkd/checkpoints/<run-root> \
  -name '*.txt' -exec tail -n 60 {} \;
```

### 6.2 不重新训练，直接测试

```bash
cd /root/autodl-tmp/mtkd/MTKD-RL

python - <<'PY'
import glob
import logging
import types

import torch
import torch.nn as nn

from dataset.cifar100 import get_cifar100_dataloaders
from models import model_dict
from train_loops import test

root = "/root/autodl-tmp/mtkd/checkpoints/student_avg_full"
paths = sorted(glob.glob(root + "/**/ShuffleV2*.pth.tar", recursive=True))
device = torch.device("cuda:0")
torch.cuda.set_device(0)

_, val_loader = get_cifar100_dataloaders(
    data_folder="/root/autodl-tmp/mtkd/data",
    batch_size=64,
    num_workers=8,
)

criterion = nn.CrossEntropyLoss().to(device)
args = types.SimpleNamespace(gpu=0, rank=0)
args.logger = logging.getLogger("eval")
args.logger.setLevel(logging.INFO)
args.logger.addHandler(logging.StreamHandler())

for path in paths:
    print("\nCheckpoint:", path)
    checkpoint = torch.load(path, map_location=device)
    state_dict = checkpoint["model"]

    # DataParallel checkpoint compatibility.
    if state_dict and next(iter(state_dict)).startswith("module."):
        state_dict = {
            k.removeprefix("module."): v
            for k, v in state_dict.items()
        }

    model = model_dict["ShuffleV2"](num_classes=100).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    top1 = test(
        checkpoint.get("epoch", 0),
        model,
        device,
        val_loader,
        criterion,
        args,
        verbose=True,
    )
    print("Saved ACC:", checkpoint.get("acc"))
    print("Re-test Top-1:", top1)
PY
```

## 7. checkpoint 结构

学生 checkpoint 是字典：

```python
{
    "epoch": epoch,       # 实际是 0-based
    "arch": args.arch,
    "model": state_dict,
    "acc": test_top1,
    "optimizer": optimizer.state_dict(),
}
```

代码先写 `epoch + 1`，后面又写一次 `epoch`，所以最终保存的是 0-based epoch。

教师 checkpoint 是：

```python
{
    "epoch": epoch,
    "model": state_dict,
    "best_acc": best_acc,
    "optimizer": optimizer.state_dict(),
}
```

## 8. 当前代码中的重要偏差

### 8.1 agent 更新不是标准策略梯度

`train_agent()` 使用：

```python
action_label = torch.ones_like(agent_pred[0])
binary_cross_entropy(agent_pred[0], action_label, weight=reward)
```

实际 action 没有进入 agent 目标。更准确地说，当前实现是在用 reward 加权的 BCE，把两个 policy head 推向全 1，而不是论文式 PG。

### 8.2 reward 粒度不同

论文式 (6) 为每个教师定义：

```text
- student CE
- alpha * KL(student, teacher_m)
- beta * feature_loss(student, teacher_m)
```

当前实现把多个教师的加权 KL 和 feature loss 合成一个样本 reward。

### 8.3 reward 被截断

```python
normalized_reward = torch.clamp(normalized_reward, min=0, max=1)
```

负 advantage 会被置零，无法降低表现差教师的权重。

### 8.4 首轮损失尺度

MTKD-RL 第一 epoch 的权重全为 1，而 AVER 对教师 loss 做 `/M`。同样四个教师时，首轮蒸馏项尺度可能相差约 4 倍。

### 8.5 agent 更新频率

默认 `agent_step=1000`，CIFAR-100 每 epoch 约 782 batch，因此 agent 在 epoch 末更新。

### 8.6 未使用参数和函数

- `--ce-weight` 未进入总损失。
- `--kd-weight` 未进入总损失。
- `get_actions()` 未在主路径调用。
- `feature_agent_actions` 被保存但未传给 agent 更新。

### 8.7 checkpoint 不完整

MTKD-RL 只保存 student 和 student optimizer，没有保存：

- `agent` state_dict；
- `agent_optimizer`；
- `feat_trans`；
- `feat_trans` 优化器状态。

因此不能从现有学生 checkpoint 完整续训 RL。

### 8.8 测试集被用于选择 best

每个 epoch 都在 CIFAR-100 test 集上验证并更新 best checkpoint。用于复现论文时可以保留原协议，但做论文改进时应使用训练集内验证集，test 只在最终评估一次。

## 9. 建议的修复顺序

先保存原始文件：

```bash
cp train_loops.py train_loops_original.py
cp models/policy.py models/policy_original.py
```

然后：

1. 修正 reward 粒度，每个教师一个 reward；
2. 修正跨教师归一化和 advantage；
3. 让真实 action 进入 policy objective；
4. 保存 agent、feat_trans 和两个 optimizer；
5. 建立独立的验证集；
6. 做 3 seeds；
7. 再做状态归一化、reward baseline 和熵正则。

## 10. 可改进方向

### 10.1 排列不变教师池

当前 `PolicyTrans` 将所有教师信息拼接，输入维度和顺序固定。可以使用：

- 每教师独立 encoder；
- DeepSets；
- cross-teacher attention；
- set transformer。

目标是同一 agent 支持不同教师数量和顺序。

### 10.2 状态标准化

embedding、logits、CE 和 KL 的数值尺度不同，可对每个教师状态单独：

- LayerNorm；
- StandardScaler；
- 统一维度投影。

### 10.3 reward 稳定性

- 保留负 advantage；
- 使用 batch/EMA reward baseline；
- 避免极小的 reward std 除零；
- 记录各教师 reward 分布。

### 10.4 权重约束

- 权重熵正则；
- 教师使用率监控；
- 防止某一教师长期支配；
- 教师缺失时的鲁棒性。

### 10.5 场景条件策略

用于后续轨行区多模态任务，可加入：

- 光照；
- 天气；
- 模态可靠性；
- 教师一致性；
- 师生差异；
- 场景难度。

## 11. 调试检查表

```text
[ ] 所有 teacher 路径存在
[ ] 模型结构名称在 model_dict 中
[ ] 输入 shape 为 [B,3,32,32]
[ ] 教师 logits 为 [B,100]
[ ] features[-2] 为 4D feature map
[ ] features[-1] 为 2D embedding
[ ] TransFeat 输出与教师数量一致
[ ] KL 和 feature loss 非负
[ ] 总 loss 无 NaN
[ ] agent loss 有输出
[ ] action 权重不是永久全等
[ ] test accuracy 使用 correct_num/total
[ ] best checkpoint 可独立加载
[ ] 最佳 epoch 和最后 epoch 都记录
[ ] 3 seeds 使用相同数据划分
```

## 12. 当前实验进度

完整当前进度、教师精度、AVER 结果和远端路径见：

```text
../MTKD_RL_PROGRESS.md
```

