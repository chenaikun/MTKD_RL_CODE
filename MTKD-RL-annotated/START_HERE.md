# MTKD-RL 源码副本阅读入口

本目录是原 `../MTKD-RL` 的独立代码副本，保留了源码内容，排除了：

- `.git`
- `__pycache__`
- `.vscode`
- `.DS_Store`

副本本身仍可运行。代码解释放在以下文件中，不直接向源码插入大量注释，以免影响行号、缩进或复现实验。

## 阅读顺序

1. [01_CODE_MAP.md](01_CODE_MAP.md)
   - 全部文件、职责、目录结构和三条训练调用链。
2. [02_CORE_LINE_BY_LINE.md](02_CORE_LINE_BY_LINE.md)
   - 所有入口和核心训练循环的逐行/逐逻辑语句解释。
3. [03_MODELS.md](03_MODELS.md)
   - 所有模型文件、backbone、策略网络和特征转换器的逐文件说明。
4. [04_DATA_LOSS_AND_UTILS.md](04_DATA_LOSS_AND_UTILS.md)
   - 数据加载、蒸馏损失、基础循环和辅助函数的逐文件说明。
5. [05_RUNBOOK_AND_PITFALLS.md](05_RUNBOOK_AND_PITFALLS.md)
   - 运行顺序、测试方法、已知实现问题和改进建议。

## 行号约定

说明中的 `Lx-Ly` 对应当前副本文件的实际行号。续行参数、连续的特征层定义和重复的网络 block 构造通常会作为一个逻辑块解释；入口、损失、参数更新、状态转换和容易出错的行则逐行解释。

## 三条主训练路径

```text
教师监督训练
train_baseline.py
  -> helper.loops.train_vanilla / validate
  -> models/<backbone>.py

等权多教师蒸馏
train_student_avg.py
  -> train_loops.train_avg
  -> models.util.TransFeat
  -> distiller_zoo.FeatureMSELoss / FeatureKLLoss

MTKD-RL
train_student_rl.py
  -> train_loops.train
  -> train_loops.get_agent_state
  -> models.policy.PolicyTrans
  -> train_loops.train_agent
```

## 重要原则

- `models/` 只定义网络结构和模型注册表。
- `dataset/` 只负责数据读取与预处理。
- `train_loops.py` 是学生蒸馏和 MTKD-RL 的主要实现。
- `train_baseline.py` 使用 `helper/`，学生蒸馏入口不使用 `helper/loops.py`。
- `setting.py` 只保存教师 checkpoint 路径。
- `models/util.py` 与顶层 `utils.py` 是两个不同文件，包含同名函数的情况不要混淆。
- 当前仓库可运行的主实验是 CIFAR-100；虽然参数列表包含其他数据集名称，但没有对应完整训练入口。

## 当前项目状态

实验进度、远端路径、教师精度、AVER 结果和下一步命令见项目根目录：

```text
../MTKD_RL_PROGRESS.md
```

