# 本地验证记录

日期：2026-12-01。Python 3.9.6、PyTorch 2.8.0、torchvision 0.23.0、NumPy 1.26.4，macOS CPU；测试没有连接 AutoDL。

## 云端反馈与测试修正（2026-12-01）

用户首次在 AutoDL 运行时，19 项中 18 项通过；`test_legacy_dataparallel_keys` 比较源/目标权重时混用了 CUDA 与 CPU。单 GPU 环境下 `DataParallel(source)` 会把 source 移到 GPU，加载目标仍为 CPU。已将该项比较前的 source 显式移回 CPU，保留真实 DataParallel 键名加载测试。

这次只修改测试的设备处理，训练算法与 checkpoint 加载函数没有变化。后续两个相关测试（键名兼容与旧 checkpoint 独立评估）已在本地 CPU 复测；云端需重新运行测试，成功后启动 smoke。首次使用 `test && smoke`，测试失败时 smoke 尚未执行。

## 首次完整本地验证

```text
python tests/test_v2.py
Ran 19 tests in 225.863s
OK
```

19 项测试包括：

- 在实际 train() 路径中，post reward 与重新计算的更新后值一致，与更新前值不同；pre 与旧输出值一致。
- 学生及适配器 BatchNorm 每批只累计一次统计；第二次前向在异常时也恢复缓冲和随机状态；包含 dropout 的测试通过。
- 固定等权时，真实 AVER 和 RL 路径的学生/适配器梯度与更新一致，且不会更新 agent。
- dynamic=True 和真实负 reward 下，高 reward 教师权重增加、低 reward 教师权重下降；共同基线不改变梯度。
- 多尺寸特征对齐各自从原特征生成；当前四教师同尺寸下输出与旧行为完全一致。
- 保存一轮后恢复，与连续训练三轮的学生、agent、适配器、两个优化器、best 记录及所有 RNG 状态完全一致；分别检查 workers=0 与 workers=2。
- pre/post/uniform 第一轮学生和适配器更新、BN 缓冲与随机状态一致。
- last 已保存、best 尚未落盘的中断可以恢复；未保存轮次的统计会在续训前清理。
- 独立评估不调用训练、教师加载或优化器；兼容历史 DataParallel 键名。
- 不完整旧 checkpoint 的完整续训被拒绝；改变算法配置后继续同一实验被拒绝；缺失教师路径报错。
- 真实 ShuffleV2 + RegNetY-400MF、RegNetX-400MF、ResNet32x4、WRN28-4 网络，使用随机教师权重和合成图像完成两个训练/agent 更新步骤，验证实际形状、梯度与有限数值。

额外检查：28 个 Python 文件语法解析通过；启动脚本 bash 语法检查通过，9 个模式的参数分发（含带空格路径）通过；生产 CIFAR 数据加载函数结合真实 torchvision 变换、独立随机生成器，在合成图像上通过；CLI `--help` 正常。

这些检查验证程序语义和可执行性，不验证真实 CIFAR-100 精度，也不保证所有 CUDA 算子的逐位确定性。云端保持现有 PyTorch 2.1.2/CUDA 环境，先运行本地同一套测试及两轮 GPU smoke test，再开展 20 轮对照和 240 轮实验。
