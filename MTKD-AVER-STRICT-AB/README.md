# AVER 严格确定性学习率对照

2026-12-04 云端短程诊断：原配置两次运行首次记录差异为 batch_idx=0 的 gradients；严格配置两次前 10 批已记录张量和状态哈希一致。尚未定位具体算子，也未解释论文精度差距。

本实验沿用已有四个自行训练的教师，不要求作者权重。从 `checkpoints/aver_lr_ab_seed0` 的 manifest 和 source 快照继承参数和源码，验证源码、教师、数据文件哈希。保留旧实验，输出到新的 `checkpoints/aver_lr_strict_ab_seed0`。

两组 seed0、240 轮、batch64。A 使用 150/180/210，B 使用 100/150，衰减均乘 0.1。B 是对论文附录歧义的显式解释，不代表已确认作者真实实验配置。训练入口及损失实现使用原快照，运行包装层设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 和 `torch.use_deterministic_algorithms(True)`，与已通过的严格短程诊断相同；不自动替换不支持严格确定性的算子。

前 100 轮（epoch 0–99）每轮训练前后记录学生/适配器状态、优化器、Python/Torch RNG 和模块 train/eval 状态；每轮记录实际输入批次序列哈希及样本数；epoch0 记录教师状态。B 组逐轮与 A 组比较，不一致即抛错停止。最终另检查前 100 轮测试精度一致。记录有额外开销；不声称覆盖程序中所有可能状态，不等于多 seed 统计验证。完整 A 后运行完整 B，不共享训练 checkpoint。

上传本包到 `/root/autodl-fs` 后，在云端执行：

```bash
tar -xzf /root/autodl-fs/MTKD-AVER-STRICT-AB.tar.gz -C /root/autodl-tmp/mtkd
cd /root/autodl-tmp/mtkd/MTKD-AVER-STRICT-AB
bash run.sh test && bash run.sh start
bash run.sh status
```

`start` 在 screen `avg-strict-ab` 中依次训练两组；关闭 SSH 不影响后台任务。用 `bash run.sh results` 查看精度。完成状态应包含 `prefix_verified_epochs: 100`。

查看进度：

```bash
tail -n 20 /root/autodl-tmp/mtkd/checkpoints/aver_lr_strict_ab_seed0/A_code.console.log
bash run.sh status
```

切换到 B 后对应查看 `B_appendix.console.log`。若状态为 failed，查看新结果目录 `supervisor.log` 和对应 console.log；不要重复覆盖输出。旧 AVER checkpoint 不含完整续训状态，本工具不会自动从中断点续训或重新开始未完成组。

本地 CPU 回归测试覆盖：真实参数解析转交、快照/输入文件校验、100 轮合成训练记录一致、日程分叉后允许差异、注入梯度扰动自动停止、严格模式关闭时拒绝执行。云端真实 GPU 240 轮尚待运行。

这组实验只核实两种学习率日程在同一严格运行条件下的差异。即使两组仍约 78%，也不应继续调整设置以追求论文的 76.83%；届时应固定基线，转向同条件 AVER/RL 对照并单独说明与论文尚未对齐的条件。
