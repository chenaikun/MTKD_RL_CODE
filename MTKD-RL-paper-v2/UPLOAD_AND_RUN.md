# MTKD-RL-paper-v2 云端运行说明

2026-12-01。原 `MTKD-RL-paper` 保留为产生 77.87% 的 v1；请上传这个新目录，放到 `/root/autodl-tmp/mtkd/MTKD-RL-paper-v2`。这是经过诊断的修复与对照版本，不称为严格逐字论文复现，也不保证精度提升。

## 这次改动

- 默认 `--reward-timing post`：学生和特征适配器更新后，在同一批已经增强好的图像上重新前向，按各教师重新计算 reward。
- 第二次前向沿用训练模式的 batch 统计量；恢复 BatchNorm 的均值、方差及计数，避免重复累积。重用第一次前向前的随机状态，以复用 dropout 掩码；之后恢复当前随机状态，不扰动下一批训练。教师只前向一次。
- `--reward-timing pre`：保留 v1 使用旧输出的语义，用于单项对照。
- `--weight-mode uniform`：两个权重头始终固定为 1/M，不更新 agent，提供同一初始化框架下的 AVER 对照。
- 完整保存/恢复学生、agent、特征适配器、两个优化器、最佳精度与轮次、Python/NumPy/Torch/CUDA RNG 和两个 DataLoader 的随机状态。只保证按完整 epoch 恢复；未保存的半轮从最近完整轮重新开始。
- `--evaluate` 真正只评估学生；兼容旧 checkpoint 的 `module.` 键名前缀，不需要教师权重。
- 每轮对全部训练样本统计两个权重头的均值、熵、最大权重、接近 one-hot 的比例、教师选择频率、选择并列比例、原始 reward 和融合系数。均匀权重的 argmax 并列会偏向第一个索引，应结合 tie_fraction 阅读。
- 每个教师独立对齐原始学生特征，修复不同目标尺寸时的顺序依赖；默认四教师同尺寸的结果已做一致性检查。
- 自动在教师根目录内寻找四个唯一的 `*_best.pth`，无需修改 `setting.py`。日志保存源代码和教师 checkpoint 哈希，以及实际启动配置。

保持 v1 的策略网络、直接 reward 加权输出目标、归一化约定、首轮 1/M、温度 4、损失系数 1/1/5、学生初始学习率 0.05、节点 150/180/210、agent 学习率 0.1 不变。没有添加熵正则或权重下限。

本入口明确支持 CIFAR-100 单 GPU，适用于当前 4090/4090D；CPU 用于测试。旧的多进程分布式实现不纳入此次修复。新版本采用显式独立的数据随机流，所以历史 v1 数字用于参考；严格的 pre/post 对照应使用 v2 的两个开关，而不是仅对照历史 77.87%。

## 1. 上传与环境检查

可以上传整个 `MTKD-RL-paper-v2` 目录，或上传压缩包到 `/root/autodl-tmp/mtkd` 后解压。保留原版目录和日志。

```bash
cd /root/autodl-tmp/mtkd
tar -xzf MTKD-RL-paper-v2.tar.gz
cd MTKD-RL-paper-v2
python -c 'import torch, torchvision, numpy, einops; print(torch.__version__, torchvision.__version__); print("CUDA:", torch.cuda.is_available())'
bash scripts/run_autodl.sh test
```

沿用已能运行 v1 的 PyTorch/CUDA 环境。不要重新安装旧的 `requirements.txt`，它包含固定 CUDA 版本和无关依赖。若仅缺少 einops，再单独安装它。数据与教师沿用已有目录：

```text
/root/autodl-tmp/mtkd/data/cifar-100-python
/root/autodl-tmp/mtkd/checkpoints/official_teachers/teachers/models
```

默认四个教师按 RegNetY、RegNetX、ResNet32x4、WRN28-4 的顺序加载。若找到重复或缺失的教师文件，程序会报出具体路径，不会自行选择不确定的权重。

## 2. 先运行两轮 smoke test

```bash
bash scripts/run_autodl.sh smoke
```

目标总轮数仍是 240，只在完成第 2 轮后停止。第一轮强制等权，第二轮才可观察策略输出。检查无 NaN、两轮都有 `PolicyStats`、末尾有 `best_accuracy`，且 teacher accuracy 接近之前记录。

查看结果：

```bash
smoke_ckpt=$(cat /root/autodl-tmp/mtkd/checkpoints/student_rl_v2_smoke/LAST_CHECKPOINT.txt)
bash scripts/run_autodl.sh inspect "$smoke_ckpt"
```

## 3. 建议：做 20 轮 pre/post 对照

使用 screen 保持会话：

```bash
screen -S rl-v2-check
cd /root/autodl-tmp/mtkd/MTKD-RL-paper-v2
bash scripts/run_autodl.sh pre_short && bash scripts/run_autodl.sh post_short
```

两组采用同一 seed、同一初始化过程、同一数据顺序与增强随机流，主要比较 reward 时序。`Ctrl+A` 后按 `D` 可退出 screen 而继续运行。短程只用来验证机制和稳定性，不把早期精度当作最终优劣结论。

```bash
pre_ckpt=$(cat /root/autodl-tmp/mtkd/checkpoints/student_rl_v2_pre_short/LAST_CHECKPOINT.txt)
post_ckpt=$(cat /root/autodl-tmp/mtkd/checkpoints/student_rl_v2_post_short/LAST_CHECKPOINT.txt)
bash scripts/run_autodl.sh inspect "$pre_ckpt"
bash scripts/run_autodl.sh inspect "$post_ckpt"
```

需要同框架等权对照时：`bash scripts/run_autodl.sh uniform_short`。本地已经做过等权 RL 与 AVER 的实际学生更新/梯度一致性测试；这个模式用于后续完整实验，不是必须先额外跑的一项。

## 4. 从短程 checkpoint 接着训练到 240 轮

```bash
post_ckpt=$(cat /root/autodl-tmp/mtkd/checkpoints/student_rl_v2_post_short/LAST_CHECKPOINT.txt)
bash scripts/run_autodl.sh resume "$post_ckpt"
```

自动从 checkpoint 恢复参数和配置，沿原实验目录继续，从第 21 轮开始，不重复前 20 轮。目录名称仍含 `post_short`，是否完成 240 轮以日志/检查工具的 `completed_epochs` 为准。需要正式比较时，pre 或 uniform 也可按同样方式继续到相同长度。

续训请使用 `ShuffleV2.pth.tar`（last），同时保留同目录的 `ShuffleV2_best.pth.tar`。不要修改训练源码或超参数后继续同一实验；程序会检查配置、源码哈希和教师哈希。旧 v1 checkpoint 缺乏可靠的完整恢复状态，程序拒绝用于 v2 续训，仍支持独立评估。

若直接开始新的 240 轮训练：

```bash
bash scripts/run_autodl.sh full
```

这会新建实验；已有短程 post 结果时优先用 resume，以免重复训练。

## 5. 查看精度与独立评估

```bash
post_ckpt=$(cat /root/autodl-tmp/mtkd/checkpoints/student_rl_v2_post_short/LAST_CHECKPOINT.txt)
bash scripts/run_autodl.sh inspect "$post_ckpt"
bash scripts/run_autodl.sh evaluate "$(dirname "$post_ckpt")/ShuffleV2_best.pth.tar"
```

每个运行目录包含：`train_*.txt`、`policy_stats.jsonl`、`invocation_*.json`、`source_hashes.json`、`teachers.json`、last 和 best checkpoint。精度日志仍使用 `Test top-1 accuracy` / `best_accuracy`，方便沿用 grep。

仍保留旧实验每轮在 CIFAR-100 test 集评估并选 best 的协议，以避免此次时序对照再引入数据划分变化；必须同时报告 last 与 best，后续正式方法开发应单独设计验证集协议。

## 验证边界

本地测试覆盖真实训练函数的回报时序、BatchNorm/RNG 恢复、等权与 AVER 更新一致性、断点恢复和独立评估。CPU 合成测试与随机教师权重检查不等于云端真实 CIFAR-100 的 240 轮精度验证。实际 GPU 环境先通过两轮 smoke test，再开展对照；修复不承诺达到 78.39% 或超过 AVER。
