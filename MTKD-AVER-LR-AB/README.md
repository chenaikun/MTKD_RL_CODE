# AVER 学习率日程对照（2026-12-03）

目标：检查学习率节点差异是否影响本地 AVER 的精度，帮助解释历史 78.38% 与论文 Table 1 的 76.83±0.34% 的差距。

## 预先确定的实验

| 组别 | 学习率节点（0 起始 epoch） | 总轮数 | seed | 用途 |
|---|---|---|---|---|
| 历史参考 | 150/180/210 | 240 | 0 | 已完成，Best 78.38%，Last 78.09% |
| A_code | 150/180/210 | 240 | 0 | 用当前云端原 AVER 源码复跑控制组 |
| B_appendix | 100/150 | 240 | 0 | 只改变学习率节点 |

两组初始 lr=0.05，每到节点乘 0.1。B 组是对附录的一种明确解释：附录原文写了 “multiplied by 10”，存在歧义；本实验不宣称知道作者当时真实运行配置。epoch 100 对应第 101 轮。A、B 前 100 轮日程相同。

两组都从头训练，顺序执行 A 然后 B，不并行。固定相同的四个教师 checkpoint、数据、ShuffleV2、损失、seed 和训练入口。只允许 milestones、trial、checkpoint_dir 三个启动字段不同。历史源码和环境未留下完整可验证快照，所以重新训练 A 是控制当前环境和源码变化的必要补充；历史 78.38% 仍保留参考。

本工具读取云端 `/root/autodl-tmp/mtkd/MTKD-RL` 的原始 AVER 代码，复制到独立实验目录，**不修改训练实现**。不会使用 paper/v2 的训练循环。启动参数从 `student_avg_full` 的历史日志安全解析；教师路径从该源码 `setting.py` 读取，不自动换权重。计划记录代码、教师和 CIFAR 文件哈希，两组启动前核验。

## 上传和启动

上传 `MTKD-AVER-LR-AB.tar.gz` 到 AutoDL 文件存储（对应 `/root/autodl-fs`），然后在云端执行：

```bash
tar -xzf /root/autodl-fs/MTKD-AVER-LR-AB.tar.gz -C /root/autodl-tmp/mtkd
cd /root/autodl-tmp/mtkd/MTKD-AVER-LR-AB
bash run.sh start
```

`start` 先准备计划，再建立名为 `avg-lr-ab` 的后台 screen。若历史日志/参数/教师路径不符合预期，会停止并输出原因，不能把“已提交后台任务”当作“训练已正常开始”。确认：

```bash
screen -ls | grep -F avg-lr-ab
bash run.sh status
```

看到后台 screen 和 `running` 状态后即可断开 SSH。状态刚启动时可能尚未写入，稍后再查。GPU 环境检查失败会写入 `status.json`；主管输出在 `supervisor.log`。程序拒绝与检测到的其他学生训练进程同时运行。按历史 AVER 每轮约 47 秒，两组共 480 轮约 6.3 小时，另加检查和模型初始化时间；实际速度取决于云端环境。

无需重新创建或附着 screen 就能查看进度：

```bash
cd /root/autodl-tmp/mtkd/MTKD-AVER-LR-AB
bash run.sh status
```

实时查看 A 的终端日志（B 将文件名改为 B_appendix.console.log）：

```bash
tail -f /root/autodl-tmp/mtkd/checkpoints/aver_lr_ab_seed0/A_code.console.log
```

此处 Ctrl+C 仅退出 tail 查看。不要关机或释放 AutoDL 实例。原 AVER 没有完整续训能力：若训练实际中断，本工具不会从不完整 checkpoint 冒充连续恢复，也不会覆盖已有目录，请保留日志再处理。

完成后执行：

```bash
bash run.sh results
```

输出历史、A、B 的轮数、Best/Last Top-1、最佳轮次、B−A 差值，以及前 100 轮测试精度差。结果在 `/root/autodl-tmp/mtkd/checkpoints/aver_lr_ab_seed0`，另存 `results.csv` 和 `curves.csv`。

## 怎么解释结果

1. 先看 A 与历史 78.38%/78.09% 是否接近；若差异明显，历史结果与当前环境或源码尚未对齐，不把 B 相对历史的差额全归因于日程。
2. 本轮主要对比 B−A 的 **Best Top-1**，以对应已有报告口径；同时报告 Last Top-1 和曲线，不能只挑对结论有利的指标。沿用原代码每轮 test 选 best 的协议，是控制实验选择，并未解决测试集模型选择偏差。
3. 若 B 明显低于 A 且更接近论文，支持日程差异是一个贡献因素；不证明已找出全部原因，也不证明作者使用了 B。
4. 若 B 仍约 78%，日程不足以解释现有差距，应继续查教师 checkpoint、损失/模型细节和论文真实配置。若 B 更高，同样如实保留。
5. 单 seed 仅用于诊断，不能作统计显著性结论。只有结果值得追踪时再考虑配对 seeds 1/2，当前不自动增加实验。
6. 后续若用 B 日程测 RL，必须与 B 的 AVER 比较，不能拿不同日程或论文基线计算增益。

## 本地验证范围

已测试安全的历史参数解析、最终 best 复测排除、错误学习率日程拒绝，以及两组顺序子进程启动、配置差异约束、文件哈希保护和结果输出的集成流程。集成测试使用合成日志与模拟训练器，不代表真实 CIFAR-100/GPU 精度。当前未直接连接云端，真实训练由上述命令启动。

```bash
python -m unittest -v test_experiment.py
```
