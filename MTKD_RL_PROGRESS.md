## 2026-12-05 全部实验数据已汇总（后续实验暂停）

新增 [全部实验数据总表](MTKD_ALL_RESULTS_2026-12-05.md)，收录四教师训练/复测、8次完整240轮学生运行、smoke和20轮阶段、策略统计、普通/严格可重复性检查及云端结果路径。补充从已下载普通A/B日志提取的Top-5和CE；未收集数据标缺失，v2的2/20/240轮属于同一次续训，不重复计数。全部AVER均为KD+FitNet，非单KD。本次只整理已有结果，未启动或修改训练。

## 2026-12-04 最新结果：严格 AVER 学习率 A/B 两组240轮完成

依据用户提供的 `bash run.sh results` 和随后 `bash run.sh status` 输出，尚未直接读取云端文件。

| 实验 | 完成轮数 | Best Top-1 | Last Top-1 | Best人类轮次 |
|---|---:|---:|---:|---:|
| strict A_code（150/180/210） | 240 | 78.44% | 78.40% | 212 |
| strict B_appendix（100/150） | 240 | 78.19% | 77.96% | 225 |

B−A：Best -0.25、Last -0.44个百分点。前100轮（相同日程）测试精度最大差为0.0000个百分点。A对历史AVER：Best +0.06、Last +0.31个百分点。结果目录为 `checkpoints/aver_lr_strict_ab_seed0`。

用户随后已提供 `bash run.sh status`，确认 `status: completed` 和 `prefix_verified_epochs: 100`。因此两组240轮完成，且前100轮已记录的输入序列、轮前/轮后模型与适配器状态、优化器、Python/Torch RNG等以及测试精度最终核验通过。该证据范围是工具记录的状态，不代表所有中间张量或跨环境逐位一致。

本次严格设置下两种日程均约78%，未重现论文AVER(KD+FitNet)的76.83%均值。状态核验已通过，可将-0.25视作该seed及运行条件下的受控日程对照结果，不是多seed显著性证据，亦未解释与论文的全部差距。不能拿严格AVER与旧非严格RL直接计算算法净收益。下一步固定协议后做同入口、同初始化/数据条件的uniform与policy对照；暂不重训教师或以压低AVER为目标继续调日程。

汇报稿已同步更新，旧“运行中”段落保留在历史进度记录中用于追溯。

# MTKD-RL 项目进度与跨设备交接

更新时间：2026-12-04（Asia/Shanghai）

## 2026-12-04 诊断包核验：首次可见差异出现在首轮第 3 个 batch

已读取用户下载的 `aver_lr_ab_diagnostics.tar.gz`，审计报告：`/Users/monkey/Documents/Codex/2026-11-29/yue/outputs/AVER_AB_AUDIT_2026-12-04.md`；机器可读结果为同名 JSON。原始证据解包在 `work/aver_ab_audit/aver_lr_ab_seed0`，未修改云端训练源码。

25 个源码文件与 manifest 哈希一致；A/B 实际参数仅日程和实验输出名称不同，240 轮学习率全部符合计划；两组和历史日志的教师复测均为 `[79.21, 78.76, 79.09, 79.17]`。教师/数据哈希记录存在，但包未包含对应二进制文件，不能在本地重新核算。

首轮前两个 batch 的已打印指标相同（只有两位小数），batch_idx=2 的累计 CE 首次出现可见差异：A4.75/B4.76。初始权重和输入未保存哈希，不能倒推出二者逐元素相同。前100轮 B−A 平均+0.2231、平均绝对差1.0743、最大6.39个百分点。历史与 A 在相同日程下前100轮最大差也达6.91，而末轮都为78.09%；早期最大差不是最终精度方差。

原入口有 Python/Torch seed 与 cuDNN deterministic，但没有全算子严格确定性检查。PyTorch2.1.2 的 CUDA adaptive_avg_pool2d backward 是需检查的候选路径；尚无本环境实测证明具体根因，不把 NumPy seed、数据加载器或该算子单独认定为原因。

已准备 `MTKD-AVER-REPRO-CHECK`：读取同一云端 A/B 源码，原设置重复两次、严格确定性设置最多两次，各10个batch；记录初始化、输入、输出、梯度和更新状态哈希。严格模式遇到不支持的算子则报错停止，不静默修改训练算法。不会生成学生权重或开始新240轮训练。本地CPU合成路径检查完成后打包，云端尚未运行。详细限制见包内README。

## 2026-12-04 最新结果：AVER 日程 A/B 均完成，但前 100 轮轨迹未对齐

依据用户提供的 `status`（completed）和 `results` 输出：

| 实验 | 轮数 | Best Top-1 | Last Top-1 | 最佳人类轮次 |
|---|---:|---:|---:|---:|
| 历史 AVER | 240 | 78.38% | 78.09% | 210 |
| A_code（150/180/210） | 240 | 78.31% | 78.09% | 206 |
| B_appendix（100/150） | 240 | 78.04% | 77.73% | 182 |

A 相对历史的 Best 为 -0.07 个百分点，Last 相同；本次 A 再次获得约 78% 的结果。B 相对 A 的 Best 为 -0.27、Last 为 -0.36 个百分点。B Best 仍比论文 AVER 均值 76.83% 高 1.21 个百分点；这次采用附录解释日程仍未得到论文数值。

**关键限制：前 100 轮（epoch 0–99）两组日程相同，但测试 Top-1 最大差达 6.39 个百分点。** 不能把 B−A 的差值当作已经隔离出的日程因果效应；也不能将剩余差距归因于某个未验证因素。相同 seed 与源码/输入哈希并未确保相同训练轨迹。本地流程测试没有覆盖真实 GPU 两次运行的训练轨迹一致性，应在耗时完整运行前用真实短程对照检查这一点；后续补上此验证，不应让用户立即再付出两组完整训练成本。

下一步先只读诊断现有 curves.csv 和日志，定位首次分歧、最大差发生轮次、前 100 轮整体差异，并核对实际参数、教师测试结果及随机性。原训练入口有 Python/Torch seed 和 cudnn deterministic 设置；仅凭本次输出尚不能认定具体非确定性来源，也不能简单归因于漏设 NumPy seed。训练源码未修改，新 GPU 实验尚未安排。

用户随后补充前 100 轮诊断：100 轮测试精度均不相同；第 1 轮 A=17.07%、B=17.03%。较大差异出现在第 54 轮（A=63.39%、B=69.78%，B−A=+6.39）、第 97 轮（64.88%/71.03%，+6.15）及第 74 轮（65.82%/70.23%，+4.41）。分歧早于首次日程调整，不是该调整导致。首轮差异较小、后期差异较大与数值差异累积相容，但不能据此认定是 GPU 非确定性；初始化、数据顺序、运行参数及测试路径仍需证据。单轮最大差不是最终精度方差的估计，也不能宣布这两组结果完全无效。

为避免反复要求用户粘贴日志，下一步请求打包现有实验目录中的配置、源码快照和日志，排除模型权重（`*.pth*`）、缓存与锁文件，再在本地整体核对。该步骤不启动训练、不覆盖已完成实验。

结果目录仍为 `/root/autodl-tmp/mtkd/checkpoints/aver_lr_ab_seed0`。两组模型与日志均应保留。本次记录来自用户终端输出，尚未直接读取远端完整文件。

## 2026-12-03 已准备：AVER 学习率 A/B 对照（历史计划，现已完成）

用户已要求设计并进行实验。已准备独立工具包，不修改历史训练源码：

```text
本地：/Users/monkey/Documents/Codex/2026-11-29/yue/outputs/MTKD-AVER-LR-AB
上传包：/Users/monkey/Documents/Codex/2026-11-29/yue/outputs/MTKD-AVER-LR-AB.tar.gz
云端工具目录：/root/autodl-tmp/mtkd/MTKD-AVER-LR-AB
云端结果目录：/root/autodl-tmp/mtkd/checkpoints/aver_lr_ab_seed0
```

执行设计：A_code 使用节点 150/180/210，B_appendix 使用 100/150；两组均初始 lr 0.05、每到节点乘 0.1、240 轮、seed 0，从头训练，先 A 后 B。B 是对附录歧义的明确解释，不称为作者真实配置。重新训练 A 用来控制当前源码和环境变化，历史 78.38% 保留参考。自动运行仅此两组，暂不追加 RL 或更多 seeds。

工具从云端原 `MTKD-RL` 复制未修改的 AVER 源码，读取历史 AVER 日志中的全部入口参数和 setting.py 中同一组教师，记录源码/教师/数据哈希，两组只允许 milestones、trial、checkpoint_dir 不同。拒绝输入缺失、配置不符、重复启动或覆盖未完成实验。保留原 AVER 的模型选择协议；不切换到 v2 训练入口。旧 AVER 无完整续训能力，因此意外中断需另行处理，不能直接沿用 v2 的 resume 命令。

启动命令（上传压缩包到 `/root/autodl-fs` 后在云端执行）：

```bash
tar -xzf /root/autodl-fs/MTKD-AVER-LR-AB.tar.gz -C /root/autodl-tmp/mtkd
cd /root/autodl-tmp/mtkd/MTKD-AVER-LR-AB
bash run.sh start
```

会自动建立后台 screen `avg-lr-ab`。`bash run.sh status` 查看状态；`bash run.sh results` 输出历史/A/B 的 Best、Last、最佳轮次及差值，保存 results.csv 和 curves.csv。预计总用时约 6–7 小时，实际以云端速度为准。

本地四项流程测试及语法检查通过，包括合成训练器的双组端到端启动与汇总、最终 best 复测排除、错误日程拒绝、安全参数解析和源码修改检测。这些不验证 GPU/CIFAR 精度。用户于 12 月 3 日启动云端任务，12 月 4 日确认两组均完成；最终数值与轨迹不一致限制见文首。未直接连接云端。

## 2026-12-03 最新确认：v2 post 已完成 240 轮（优先阅读）

依据用户贴出的 `inspect` 输出，已完成/计划轮数均为 240；最后 checkpoint Top-1 为 **77.59%**，Best Top-1 为 **77.92%**，最佳模型在人类计数的 **第 192 轮**。设置为 `seed=0`、`reward_timing=post`、`weight_mode=policy`、`dynamic=true`。这是结果确认日期，具体训练结束时间和最终最佳模型复测日志尚未提供。

| 实验（均为 240 轮、seed 0） | Best Top-1 | Last Top-1 | Best 相对 AVER |
|---|---:|---:|---:|
| AVER | 78.38% | 78.09% | — |
| 原始 RL | 78.08% | 77.81% | -0.30 个百分点 |
| paper v1 | 77.87% | 77.53% | -0.51 个百分点 |
| paper v2 post | **77.92%** | **77.59%** | **-0.46 个百分点** |

v2 post 的 Best 比 v1 高 0.05 个百分点，比原始 RL 低 0.16 个百分点；Last 比 AVER 低 0.50 个百分点。本次修复版仍未超过本地 AVER。单 seed 且版本间有其他实现差异，不能将这 0.05 个百分点归因于回报时序修复，也不能宣称显著提升或严格复现论文。v2 pre 目前仅确认到 20 轮，不能用它与 post 的 240 轮结果作最终精度比较。

实际运行目录保持不变（名称含 smoke，但已完整续训）：

```text
/root/autodl-tmp/mtkd/checkpoints/student_rl_v2_smoke/ShuffleV2_v2_smoke_seed0_20261201_193950_001769
```

最佳模型文件为该目录的 `ShuffleV2_best.pth.tar`；`ShuffleV2.pth.tar` 是最后一轮模型。用户曾在第 32 轮中途主动中断普通 SSH 内的训练，随后以 `screen -dmS rl-v2-full ... resume` 重启；当前 checkpoint 已确认完成全部 240 轮。未直接连接云端核验文件。

下一步先保留完整实验目录与源码，检查末期训练曲线和全样本教师权重统计，尤其关注第 20 轮已观察到的逐样本权重集中是否持续。暂不据此继续增加训练轮数、扩展其他学生或同时修改多个超参数。若要判定时序修复的最终影响，需要匹配的 v2 pre 完整对照；后续是否投入该实验，应结合研究主线与 GPU 预算决定。不能仅凭精度表把权重集中认定为下降原因。

### 2026-12-03 补充核对：为什么本地 AVER 高于论文

进一步核验官方源码：本地父仓库将 `MTKD-RL` 记录为 mode 160000 的 gitlink，指向 `4e2b62adb2bab0d3fde4118e19c4ac2fb8006991`；但当前可访问的本地 `MTKD-RL` 目录为空，且父仓库没有相应 `.gitmodules` 映射，不能以父仓库 git status 断言子目录源码未修改。已直接读取 `winycg/MTKD-RL` 在该 commit 的官方 `train_student_avg.py`、`train_student_rl.py`、`utils.py` 和 `train_loops.py`，确认 **官方发布源码本身就使用初始 lr=0.05、节点 150/180/210、每次乘 0.1**，与用户云端 AVER 日志一致；这一日程不是用户改错的证据。RL 的 agent 优化器另用固定 lr=0.1，学生训练循环的 adjust_lr 不作用于 agent。云端工作区是否存在其他修改仍需在云端检查 Git diff。A/B 实验应称“官方代码日程与附录解释日程的敏感性对照”，不能称为修复用户错误的日程。

论文 Table 1 的 ShuffleNetv2 对应 AVER (KD+FitNet) 为 76.83±0.34%，AVER (KD) 为 75.77±0.18%；本地 AVER 同时使用 logit 和 feature 蒸馏，应对比前者。表注说明运行三次，本地目前只有 seed 0。

已核对本地论文文本与 `MTKD-RL-annotated/train_student_avg.py`、`utils.py`：附录 A.2 写的学习率节点为 100/150；发布代码本地副本默认节点为 150/180/210，每到节点乘 0.1。附录原文还写了 “multiplied by 10”，方向存在疑似笔误，不能擅自称“在 100/150 除以 10”是作者实际设置。此差异在 12 月 1 日审计报告已记录；2026-12-03 用户补充的云端 AVER 日志已确认实际执行节点为 150/180/210。仅以学生结构、教师名称、总轮数相同，不能称完整训练协议一致。

日志中 epoch 99/100/149 的 lr 均为 0.0500；epoch 150/179 为 0.0050；epoch 180/209 为 0.0005；epoch 210 打印为 0.0001。按已读代码每次乘 0.1 的公式，最后一段实际 lr 应为 0.00005，四位小数日志不足以显示该精度。日志 epoch 从 0 开始，节点 150/180/210 分别对应人类计数的第 151/181/211 轮。该结果确认协议差异，尚未量化其对 Top-1 的影响。

本地教师为重新训练的权重，Top-1 为 79.20/78.78/79.09/79.16%，论文为 78.87/79.15/79.59/79.37%。三个本地教师的 Top-1 低于论文，因此不能简单归因为本地教师更强；教师权重不同是已知差异，其对蒸馏的净影响尚未量化。

本地 AVER 的 best-last 差仅 0.29 个百分点，即使采用 last 78.09%，仍比论文均值高 1.26 个百分点，所以“只因选 best”不足以解释差距。单 seed 与三次运行统计的差异也不能直接作为 1.55 个百分点的已证实原因。

下一步如需解释 1.55 个百分点的差距，可在保留原 AVER 的前提下，核实其完整启动配置，再做只改学习率节点为 100/150、每次乘 0.1 的 AVER 对照；这应标注为对附录疑似笔误的一种解释，而非已知作者真实配置。需要从头训练并写入独立目录，不能从已完成的 240 轮 checkpoint 续训来测试早期日程。当前尚未启动该实验。若转用该日程评估 RL，AVER 与 RL 都须匹配日程。不要为贴近论文数字而人为降低 AVER，也不要用论文较低的 AVER 替代本地基线计算 RL 增益。

## 2026-12-01 已交付：独立修复版 MTKD-RL-paper-v2（历史记录）

### 当时的短程结果：pre/post 均已完成 20 轮，精度对照已补齐

依据用户提供的终端日志和截图记录，尚未直接连接云端读取文件。

| 实验 | 已确认轮数 | Last Top-1 | Best Top-1 | 最佳轮次 |
|---|---:|---:|---:|---:|
| v2 pre（旧输出回报） | 20 | 65.38% | 65.38% | 20 |
| v2 post（更新后回报） | 20 | 65.26% | 65.74% | 16 |

pre 的 checkpoint 检查输出已确认计划总轮数为 240，设置为 `seed=0`、`reward_timing=pre`、`weight_mode=policy`、`dynamic=true`。实际目录：

```text
/root/autodl-tmp/mtkd/checkpoints/student_rl_v2_pre_short/ShuffleV2_v2_pre_short_seed0_20261201_200627_266640
```

20 轮对照中，post 的 Best Top-1 比 pre 高 **0.36 个百分点**，但 Last Top-1 低 **0.12 个百分点**。最佳与末轮的方向不一致，且仅为单 seed 的早期结果，不能认定 post 已稳定提分，也不能判断其最终能否超过 AVER。

post 在 **2026-12-01 20:59:40（日志时间）** 完成最佳模型复测并按计划停止。Last Top-5 为 89.74%，分类损失为 1.41072；Best Top-5 为 89.71%，分类损失为 1.36425。这里是短程结果，不能直接与历史 240 轮精度作方法优劣比较。

post 由两轮 smoke checkpoint 续训，仍保存在以下目录，不是 `student_rl_v2_post_short`：

```text
/root/autodl-tmp/mtkd/checkpoints/student_rl_v2_smoke/ShuffleV2_v2_smoke_seed0_20261201_193950_001769
```

该实验两轮 smoke 的 best/last Top-1 为 30.38%，Top-5 为 62.07%；随后续训到 20 轮，没有重新开始。

第 20 轮全体 50,000 个训练样本的策略统计：

- Logit 教师平均权重约 `[0.338616, 0.000234, 0.348623, 0.312527]`，按 RegNetY、RegNetX、ResNet32x4、WRN28-4 顺序；第二个教师平均权重约 0.0234%。
- Logit 平均最大权重 0.9701，平均熵 0.0755 nats；81.294% 的样本最大权重 ≥0.99。
- Feature 平均最大权重 0.9699，平均熵 0.0768 nats；81.124% 的样本最大权重 ≥0.99。
- Logit argmax 频率约 `[33.898%, 0%, 34.894%, 31.208%]`。属于逐样本权重高度集中，选择分散到第 1/3/4 个教师；不能说全数据只使用同一个教师。
- 每轮 agent 更新 782 步；策略分支融合系数 logit 约 0.99921、feature 约 0.99896。融合系数与教师权重是不同统计量。

这些统计说明更新后回报版本也出现了高度集中的教师权重，尚不能证明它对最终精度有害或有益。pre 精度已补齐，但完整权重统计尚未提供；两组接近的分支融合系数不能替代教师权重分布的对照。

速度记录：第 8 轮 checkpoint 时间为 20:39:26，第 20 轮为 20:59:39，间隔 1,213 秒，后 12 轮平均 **101.08 秒/轮**（含训练、策略更新、测试及保存之间的整体间隔）。这是日志实测区间，不能由此单独确定减速来源。

当时建议（现已执行完成，请勿重复启动）：保持现有训练代码及参数，将已完成 20 轮的 post 续训至计划的 240 轮，获得修复版完整结果。若要判断回报时序本身对最终精度的影响，仍需匹配的 pre 完整训练；不能用 v1 历史结果代替这一控制实验。

在已有 screen 会话中执行（从第 21 轮继续；不附加 `--stop-after-epoch 20`）：

```bash
cd /root/autodl-tmp/mtkd/MTKD-RL-paper-v2
post_ckpt=$(cat /root/autodl-tmp/mtkd/checkpoints/student_rl_v2_smoke/LAST_CHECKPOINT.txt)
bash scripts/run_autodl.sh resume "$post_ckpt"
```

post 的输出仍保存在上述 `student_rl_v2_smoke` 目录。按已测约 101 秒/轮估计，剩余 220 轮约需 6.2 小时，实际用时可能变化。训练结束后读取简短精度输出：

```bash
bash scripts/run_autodl.sh inspect /root/autodl-tmp/mtkd/checkpoints/student_rl_v2_smoke/LAST_CHECKPOINT.txt | sed -n '1,8p'
```

### v2 交付与检查历史

用户已要求修改代码并准备上传云端。已完成独立版本，原 `MTKD-RL-paper` v1 源码及 77.87% 历史结果保留。

云端首次检查反馈：19 项测试中 18 项通过，`test_legacy_dataparallel_keys` 的比较混用 CUDA/CPU；当时由于命令用 `&&` 连接，GPU smoke 未启动。之后已修正该测试的设备处理并更新上传包，训练源码不变；用户随后成功运行两轮 GPU smoke，再续训到 20 轮。

```text
本地目录：/Users/monkey/paper/MTKD_RL/MTKD_RL_CODE/MTKD-RL-paper-v2
建议云端：/root/autodl-tmp/mtkd/MTKD-RL-paper-v2
上传压缩包：/Users/monkey/Documents/Codex/2026-11-29/yue/outputs/MTKD-RL-paper-v2.tar.gz
```

说明文档：[UPLOAD_AND_RUN.md](MTKD-RL-paper-v2/UPLOAD_AND_RUN.md)。验证记录：[VALIDATION.md](MTKD-RL-paper-v2/VALIDATION.md)。

已实现：

- 默认更新学生及适配器后重新前向计算 reward；复用相同图像与随机掩码，恢复额外前向产生的 BN 统计和随机状态。
- `--reward-timing pre/post` 和 `--weight-mode policy/uniform`；保留 v1 的其他算法目标和默认超参数，便于单项对照。
- 完整 epoch 边界续训，恢复模型、策略、适配器、优化器、RNG、数据随机流和历史 best；独立评估支持旧 DataParallel checkpoint。
- 全样本的双权重头/回报统计、源码与教师哈希；教师路径自动从已有 AutoDL 根目录查找。
- 修复混合尺寸特征对齐的顺序依赖，验证当前默认同尺寸配置的行为不变。

本地 **19 项 CPU 测试全部通过**，包含真实四教师/ShuffleV2 网络结构的合成训练，以及 workers=0/2 的连续训练和续训完整状态一致性。数据加载变换和启动脚本也已检查。交付后先取得 20 轮短程结果；2026-12-03 已确认 v2 post 完成 240 轮，见文首。

最初交付时的运行命令（历史记录，请勿重复启动已完成的 smoke/pre）：

```bash
cd /root/autodl-tmp/mtkd/MTKD-RL-paper-v2
bash scripts/run_autodl.sh test
bash scripts/run_autodl.sh smoke
# 两轮正常后：
bash scripts/run_autodl.sh pre_short && bash scripts/run_autodl.sh post_short
```

实际 post 使用 smoke checkpoint 的 resume，未按这段历史命令新建 post_short；后续以实际保存目录为准。

smoke 运行两轮；short 在计划 240 轮的配置下完成前 20 轮停止，可使用 `resume` 从第 21 轮继续。不会重复已完成的短程训练。各模式的 last 路径记录在对应 checkpoint 根目录的 `LAST_CHECKPOINT.txt`。旧 v1 checkpoint 仅用于评估，不用于 v2 完整续训。新版本是明确解释下的修复与对照实现，不标为已严格复现论文，也不保证超过 AVER。

## 2026-12-01 审计结论与方法速记（v2 修复前的记录）

本节依据用户提供的训练日志及 2026-12-01 本地代码审计更新。后文 2026-11-30 的记录保留用于追溯，其中“已严格按论文修改”“负 advantage 已保留”等旧判断已被本节修正。论文有歧义的地方，应记录采用的解释，不能把某一种修改自动认定为官方正确实现。

### 已完成的三组实验

均为 CIFAR-100、ShuffleV2、四教师、240 epochs、seed 0；RL 两组使用 `--dynamic`。结果来自用户提供的 AutoDL 日志，尚未直接连接远端核验源码哈希。

| 版本 | Best Top-1 | Last Top-1 | Best 相对 AVER |
|---|---:|---:|---:|
| AVER | 78.38% | 78.09% | — |
| 原始 RL | 78.08% | 77.81% | -0.30 个百分点 |
| MTKD-RL-paper 修改版 v1 | 77.87% | 77.53% | -0.51 个百分点 |

修改版于 **2026-11-30 23:17:54（日志时间）** 完成最佳模型重载复测。Best Top-5 为 94.78%，Last Top-5 为 94.79%；对应分类损失分别为 0.95041、0.94388。最终日志 epoch 为 239，即完成 240 轮。最佳 checkpoint 所属 epoch 尚未读取，不能把末尾复测使用的 epoch 239 当作最佳轮次。

修改版完整运行目录：

```text
/root/autodl-tmp/mtkd/checkpoints/student_rl_paper_full/ShuffleV2_cifar100_rl_paper_seed0_4_RegNetY_400MF_RegNetX_400MF_resnet32x4_wrn_28_430-11-2026_19-54-42
```

注意目录是 `student_rl_paper_full`，而不是 `student_rl_paper`。本次结果归档为“修改版 v1 的单 seed 实验”，不标为已验证的严格论文复现。

论文 Table 1 对应列的 AVER 为 76.83±0.34%，MTKD-RL 为 78.39±0.14%，是三次运行的统计结果。本地 AVER 高出其参考值 1.55 个百分点，比较时仍需核对训练与模型选择协议；一个 seed 的最佳值不能与三次统计视为等价。

### 方法速记：只先记住这一个训练循环

论文依据为本地 11 页版本 [MTKD-RL arXiv 论文](tmp/pdfs/MTKD-RL-arxiv-2502.18510.pdf)，重点看 Figure 1、Eq. (5)–(8)、Algorithm 1/2；需要对照策略网络结构时再看 Appendix A.1。

```text
图像 → 冻结的多个教师 + 正在训练的学生
     → 状态：教师表现、教师/学生预测与特征的差距等
     → 策略网络：输出每个样本的教师权重（logit、feature 两组）
     → 学生：用加权蒸馏损失更新参数
     → 回报：根据学生表现及师生差距给出反馈
     → 用收集的反馈更新策略，再进入下一轮
```

对应当前默认损失，可简记为：

```text
学生损失 = CE + Σ_m w_logit[m] × KL_m + 5 × Σ_m w_feature[m] × MSE_m
AVER：两个权重头都固定为 1/4
RL：希望根据样本状态学习两个权重头
```

教师提供知识，学生接受蒸馏，agent 决定训练时各教师的贡献。论文的训练意图是更新学生后获得反馈；当前代码复用了更新前输出，这正是要验证和修复的差异。该项目的学生分类测试路径只运行学生模型。

### 已审计确认，以及尚未证明的部分

审计报告：[MTKD_RL_PAPER_AUDIT_2026-12-01.md](/Users/monkey/Documents/Codex/2026-11-29/yue/outputs/MTKD_RL_PAPER_AUDIT_2026-12-01.md)。报告附有 CPU 诊断结果和源码哈希，训练源码未因本次审计而修改。

1. **真实训练路径的 reward 仍使用更新前输出。** 虽然计算语句位于 `optimizer.step()` 后，张量没有重新前向。合成测试已确认；修复时必须说明第二次前向的 BatchNorm 处理方式。
2. **续训与独立评估入口有缺陷。** 包括 DataParallel 键名前缀、恢复状态不完整、epoch 重复和 `--evaluate` 未生效；这些不解释未中断的本次完整训练掉点。
3. **不能再宣称逐字实现 Eq. (7)。** 印刷更新符号与奖励更好教师的文字目标存在冲突，当前代码采用奖励最大化方向。翻转符号并非合理的自动修复。
4. **“真实训练保留了负 advantage”的旧说明不成立。** 当前归一化对负损失 reward 通常产生全正值；但共享基线在权重和为 1 的线性目标中梯度抵消，不能因此推断差教师权重不会下降。
5. **agent 不是每轮只有一步更新。** 默认在 epoch 末集中触发，但内部逐个历史 batch 更新，约 782 步/epoch。更改此机制应独立记录。
6. **日志表明末期部分样本权重高度集中。** 不同记录选择不同教师；还不能认定全数据只选同一教师。当前目标本身可能偏向极端权重，但尚未证明这就是精度下降的原因。
7. **首轮 1/M 是主动改动。** Algorithm 1 写的是全 1，因此修改版同时改变了多个因素，不是单变量实验。

本地诊断使用 CPU/PyTorch 2.8.0，没有实际远端教师 checkpoint 和 CIFAR-100 完整验证。修复后能否超过 AVER、能否达到论文数值，仍需实验回答。

### 下一步：先获得可解释的对照，再决定正式训练

以下保留审计时制定的计划。独立 v2 修复、正确性检查及等权与 AVER 的更新/梯度检查现已完成；云端 pre/post 的 20 轮对照已补齐。2026-12-03 已确认 post 完成 240 轮，最终结果与后续建议见文首。

1. 保留三组历史实验。先备份远端实际源码、启动参数、日志与 checkpoint；本地源码哈希不能替代远端版本确认。暂不扩展 Table 1 的其他学生和更多 seeds。
2. 在独立版本中修复 reward 时序、续训和评估入口。明确 BatchNorm 的额外前向协议；用小型自动测试验证反馈确实来自更新后的学生、评估不训练、续训恢复完整状态。
3. 做便宜的 AVER 一致性检查：同一 batch、同一学生和适配器参数、同一损失系数下，把两个权重头都固定为 1/4，对比 AVER 与 RL 路径的损失和梯度。先排除训练框架差异。
4. 做两组匹配的约 20 轮诊断：一组保留 v1 的旧输出 reward，一组采用重新前向的更新后 reward。固定相同初始化、数据顺序和其他超参数；不能只设相同 seed 就假设两个入口自动一致。记录两个权重头的熵、最大权重、教师选择频率及 reward 分布。
5. 短程实验用于检查机制和数值，不能据此宣布最终精度优劣。通过正确性检查后，再安排匹配 240 轮及多 seed 的正式比较；熵正则、权重下限、agent 学习率分别作为后续独立消融。

研究主线仍是用户已确定的公开 RGB–红外数据上的多模态检测蒸馏。CIFAR 阶段的目标是获得可信的基线、可解释的实现和可复用训练框架。若规范对照仍未观察到增益，应如实报告，再推进多模态教师互补性与静态蒸馏基线；不把精确达到 78.39% 当作继续课题的前提。

## 给新对话的说明

请先阅读本文档，再继续工作。当前目标不是重新调研或从头配置，而是：

1. 继续复现 CIFAR-100 上的 AVER 和原始 MTKD-RL；
2. 确认代码实现与论文公式的差异；
3. 在稳定复现的基础上进行算法改进；
4. 后续研究课题是“强化学习引导的多模态集合智能体知识蒸馏”，面向轨行区/交通复杂场景目标检测。

SSH 密码没有写入本文档，请从私有渠道获取，不要把密码提交到 Git。

## 2026-11-30 进展与核心结论（历史记录，修正见文首）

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

## 2026-11-30 创建：MTKD-RL-paper（修改版 v1，历史记录）

> 2026-12-01 核验说明：下述“符合论文公式”“负 advantage 被保留”和 smoke test 建议是当时的判断，部分已被后续审计修正。该版本现已完成 240 轮，best 为 77.87%；不要按这里的旧计划重复启动。具体差异与下一步以文首和审计报告为准。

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
- 原始 RL 在该 seed 下的 best 和 last 分别比 AVER 低 0.30、0.28 个百分点；
- 修改版 MTKD-RL-paper v1 已完成 240 轮，best 77.87%，last 77.53%，best 比 AVER 低 0.51 个百分点；
- 本地代码/论文审计及 CPU 诊断已完成；原 v1 保留，独立 v2 已修复 reward 时序、续训、评估等问题，19 项测试通过；云端 post 已完成 20 轮，best 65.74%、last 65.26%，pre 精度待补。

下一步读取 pre 的精度和完整策略统计，与已完成的 post 20 轮结果对照，再决定是否继续完整训练。无需重跑已完成的教师、三项历史 seed 0 实验或这次短程实验。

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
3. 修改版 MTKD-RL-paper v1 240 epochs、seed 0 已完成（best 77.87%，last 77.53%），目录为 `student_rl_paper_full`；
4. 当前 `setting.py` 是否仍指向四个 official 教师；
5. 2026-12-01 审计和 CPU 诊断已完成，先读已有报告；审计本身没有修改训练源码；
6. 修改前保存远端实际源码与参数，保留 v1 和原版，不覆盖历史实验；
7. 不要重复训练已经确认正常的四个教师；
8. 独立 v2 修复、19 项本地测试和云端 post 20 轮已完成；下一项是补齐 pre 精度和策略统计进行比较，暂不扩展新的学生和 seeds；
9. 阅读原版源码副本时可从 `MTKD-RL-annotated/START_HERE.md` 开始，并结合最新审计理解差异。

推荐检查命令：

```bash
find /root/autodl-tmp/mtkd/checkpoints -maxdepth 2 -type d | sort
screen -ls
git status --short
```

## 2026-12-04 启动参数修复

首次云端诊断在参数解析时退出：`unrecognized arguments: train_student_avg.py`。原因是从 manifest 命令截取参数时使用 `[2:]`，重复传入脚本名；现改为 `[3:]`，跳过 Python、`-u` 和脚本名。新增实际解析转交参数的回归检查，修复前复现相同错误，修复后 3 项 CPU 测试通过。尚未得到云端 GPU 诊断结果。

## 2026-12-04 云端可重复性诊断完成及严格 A/B 准备

用户返回结果：baseline 两次首次可观测差异为 batch_idx=0 的 gradients；strict 两次前 10 个 batch 已记录张量和状态哈希全部一致；诊断进程已退出。说明原配置在该 GPU 环境存在训练计算可重复性差异，尚未定位具体算子，不足以解释与论文精度差距，也不保证完整 240 轮严格一致。

已准备独立 `MTKD-AVER-STRICT-AB` 解压目录、同名 tar.gz 和 sha256，保留旧实验。继承旧 A/B manifest/source/教师/数据并校验哈希，两组启用已通过短程诊断的严格设置，前 100 轮记录实际输入序列、轮前/轮后学生/适配器/优化器/Python-Torch RNG 等状态，B 每轮核对 A，不一致自动停止。最终另核对前 100 轮测试精度。各从头训练 240 轮，输出 `checkpoints/aver_lr_strict_ab_seed0`。本地 5 项 CPU 回归测试通过，包含参数解析、真实子进程调度的合成测试和差异注入；真实 GPU 完整实验尚未启动。

继续使用已有四个自行训练的教师，无需重训。此组只核实学习率日程的影响，不承诺复现论文 76.83%。若严格两组仍约 78%，固定复现基线再做同条件 AVER/RL 比较，避免以压低 AVER 到论文数值为目标。

## 2026-12-04 汇报材料与代码定位

新增 [实验汇报与代码阅读笔记](MTKD_EXPERIMENT_BRIEF_2026-12-04.md) 及 [实际源码 diff 附件](MTKD_CODE_REVIEW_2026-12-04/README.md)，包含根目录用途、论文设置对照、全部已确认成绩、原版到 v1/v2 修改及文件行号、常见问答和阅读顺序。57 个代码链接及行号已检查，89 个源码/脚本文件记录 SHA256；本次未修改训练源码。

用户已确认严格 A/B 工具 5 项云端测试通过并启动；最后提供日志确认 A 组 epoch0、1 完成，约58秒/轮（包含轮间间隔），B尚无完成结果。汇报中仍标记进行中，不将耗时预测当作完成证明。
