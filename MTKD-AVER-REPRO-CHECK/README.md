# AVER 短程可重复性诊断

只诊断已有 A/B 源码快照的前 10 个 batch，不启动 240 轮训练。实际使用旧 AVER 的模型初始化、教师加载、数据加载和 train_avg 损失/优化路径。训练代码文件不改动，运行时增加记录 hooks。

依次启动 baseline_1、baseline_2（原有随机性设置）；strict_1、strict_2 增加 `torch.use_deterministic_algorithms(True)`，并在进程启动前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。每个进程最多更新 10 个 batch，总计最多 40 次。严格模式若遇到不支持确定性执行的算子，会记录错误并停止后续检查；不会自动替换算子或绕过错误。一次算子报错仅说明该路径缺少严格确定性保证，不足以证明它是此前两组轨迹不同的唯一原因。

记录学生/适配器/教师初始状态，逐批输入、标签、Torch RNG、学生和适配器输出、梯度、更新后状态及优化器哈希。观察最早在哪个阶段产生差异。初始两位小数损失相同不能替代张量一致性检查。

哈希计算会同步 GPU 并增加耗时，是诊断扰动；若带记录的路径一致，不能反推没有记录的完整训练必然一致。十批一致也不能证明 240 轮一致。此工具不承诺精度改善。

原目录 `/root/autodl-tmp/mtkd/checkpoints/aver_lr_ab_seed0/source` 和教师 checkpoint 必须保留。源码和教师文件哈希会与 A/B manifest 比较。诊断输出独立保存到 `/root/autodl-tmp/mtkd/checkpoints/aver_repro_check`。没有学生模型 checkpoint 写出；完成 10 次更新后主动终止训练循环，记录状态 `completed_10_batches`。这不是训练错误。

上传 `MTKD-AVER-REPRO-CHECK.tar.gz` 到 `/root/autodl-fs` 后：

```bash
tar -xzf /root/autodl-fs/MTKD-AVER-REPRO-CHECK.tar.gz -C /root/autodl-tmp/mtkd
cd /root/autodl-tmp/mtkd/MTKD-AVER-REPRO-CHECK
bash run.sh start
```

自动后台 screen `avg-repro`。等待结束后：

```bash
cat supervisor.log
bash run.sh summary
```

返回汇总或错误即可。若需完整诊断记录：

```bash
tar -czf /root/autodl-fs/aver_repro_check.tar.gz -C /root/autodl-tmp/mtkd/checkpoints aver_repro_check
```

本地验证：脚本语法、CPU 合成训练路径十步终止、状态记录、相同初始条件下记录对比与不完整检查。没有本地 CUDA 或真实教师文件，因此云端实际算子行为仍待验证。不要在其他 GPU 训练任务运行时启动此诊断。输出目录已存在时不自动覆盖。

## 2026-12-04 启动参数修复

首次云端诊断在参数解析时退出：`unrecognized arguments: train_student_avg.py`。原因是从 manifest 命令截取参数时使用 `[2:]`，重复传入脚本名；现改为 `[3:]`，跳过 Python、`-u` 和脚本名。新增实际解析转交参数的回归检查，修复前复现相同错误，修复后 3 项 CPU 测试通过。尚未得到云端 GPU 诊断结果。
