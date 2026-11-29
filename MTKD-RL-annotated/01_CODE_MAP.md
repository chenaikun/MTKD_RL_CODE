# 文件总览与调用链

## 1. 目录树

```text
MTKD-RL-annotated/
├── README.md
├── requirements.txt
├── setting.py
├── train_baseline.py
├── train_student_avg.py
├── train_student_rl.py
├── train_loops.py
├── utils.py
├── dataset/
│   ├── base.py
│   └── cifar100.py
├── distiller_zoo/
│   ├── __init__.py
│   └── feature_mse_mtkd_rl.py
├── helper/
│   ├── __init__.py
│   ├── loops.py
│   ├── pretrain.py
│   └── util.py
└── models/
    ├── __init__.py
    ├── mobilenetv2.py
    ├── policy.py
    ├── regnet.py
    ├── resnet.py
    ├── ShuffleNetv1.py
    ├── ShuffleNetv2.py
    ├── util.py
    ├── vgg.py
    └── wrn.py
```

## 2. 每个源文件的职责

| 文件 | 核心职责 | 是否主运行入口 |
|---|---|---|
| `README.md` | 安装、CIFAR-100 数据准备、教师和两种学生训练命令 | 否 |
| `requirements.txt` | Python/CUDA 依赖版本 | 否 |
| `setting.py` | 教师名称到 checkpoint 路径的字典 | 否 |
| `train_baseline.py` | 训练单个教师或普通学生基线 | 是 |
| `train_student_avg.py` | 等权多教师 KD 训练入口 | 是 |
| `train_student_rl.py` | MTKD-RL 训练入口 | 是 |
| `train_loops.py` | AVER、MTKD-RL、agent 更新和测试的核心循环 | 否，被学生入口导入 |
| `utils.py` | 学生脚本共用工具：KL、LR、精度、日志、FLOPs | 否 |
| `dataset/cifar100.py` | CIFAR-100 Dataset、变换和 DataLoader | 否 |
| `dataset/base.py` | 可选 NVIDIA DALI 迭代器封装，主 CIFAR 流程不使用 | 否 |
| `distiller_zoo/feature_mse_mtkd_rl.py` | 特征 MSE/通道归一化 KL | 否 |
| `helper/loops.py` | 教师监督训练的 train/validate | 否 |
| `helper/util.py` | 教师训练使用的精度、LR、JSON、分布式归约 | 否 |
| `helper/pretrain.py` | 历史蒸馏初始化代码，主入口未调用 | 否 |
| `models/__init__.py` | 模型函数导入和 `model_dict` 注册表 | 否 |
| `models/policy.py` | `Policy` 与 `PolicyTrans` 两个策略网络 | 否 |
| `models/util.py` | `TransFeat`、`Embed`、回归器和其他 KD 工具 | 否 |
| `models/resnet.py` | CIFAR ResNet 系列 | 否 |
| `models/wrn.py` | WideResNet 系列 | 否 |
| `models/regnet.py` | RegNetX/RegNetY | 否 |
| `models/ShuffleNetv1.py` | ShuffleNetV1 | 否 |
| `models/ShuffleNetv2.py` | ShuffleNetV2 | 否 |
| `models/mobilenetv2.py` | MobileNetV2 | 否 |
| `models/vgg.py` | CIFAR VGG 系列 | 否 |

## 3. 训练教师调用链

```text
python train_baseline.py
    parse_option()
    main()
    main_worker()
        model_dict[model](num_classes=100)
        get_cifar100_dataloaders()
        helper.util.adjust_learning_rate_cifar()
        helper.loops.train_vanilla()
        helper.loops.validate()
        torch.save({model, optimizer, best_acc, epoch})
```

教师 checkpoint 只保存测试集最优模型，不保存每个 epoch 的独立文件。

## 4. 等权学生调用链

```text
python train_student_avg.py
    main()
    main_worker()
        load_teacher_list()
        model_dict[student](num_classes=100)
        get_teacher_feat_dims()
        get_feat_trans()
        criterion = CE + DistillKL
        get_cifar100_dataloaders()
        train_loops.train_avg()
            student forward: features, logits
            TransFeat(student feature)
            all teacher forward with no_grad
            CE + mean teacher KL + feat_weight * mean feature loss
            backward / optimizer step
        train_loops.test()
        save current and best student checkpoint
```

## 5. MTKD-RL 调用链

```text
python train_student_rl.py
    main()
    main_worker()
        load_teacher_list()
        model_dict[student]
        get_agent()
        get_feat_trans()
        train_loops.train()
            student/teacher forward
            get_agent_state()
            PolicyTrans(state) -> logit weights, feature weights
            weighted CE + KL + feature loss
            student optimizer step
            compute rewards
            store episode history
            every agent_step batches:
                train_loops.train_agent()
        test()
        save current and best student checkpoint
```

## 6. 关键张量契约

### 输入

```text
CIFAR-100 image: [B, 3, 32, 32]
label:           [B]
```

### 每个 backbone 调用

```python
features, logits = model(x, is_feat=True)
```

```text
logits:      [B, 100]
features:    list，长度通常为 5
features[-1]: 分类层前的 pooled embedding，[B, d]
features[-2]: 分类层前的 spatial feature map，[B, C, H, W]
```

### 特征转换

```text
学生 features[-2]: [B, C_s, H_s, W_s]
TransFeat:         对每个教师分别输出一个 [B, C_t, H_t, W_t]
```

### 策略

```text
logit weights:   [B, M]
feature weights: [B, M]
M = 教师数量
```

## 7. 文件之间的依赖

```text
train_student_avg.py ─┬─> train_loops.train_avg
                      ├─> models.util.TransFeat
                      ├─> distiller_zoo.FeatureMSELoss
                      └─> dataset.cifar100

train_student_rl.py ──┬─> train_loops.train
                      ├─> models.policy.PolicyTrans
                      ├─> models.util.TransFeat
                      ├─> distiller_zoo.FeatureMSELoss
                      └─> dataset.cifar100

train_baseline.py ────┬─> helper.loops
                      ├─> helper.util
                      └─> dataset.cifar100
```

## 8. 阅读时不要混淆

- `utils.py` 和 `models/util.py` 是两个不同文件。
- `helper/loops.py` 只服务单教师 baseline。
- `train_loops.py` 服务两个多教师学生入口。
- `FeatureKLLoss` 不是 logits KD 的 KL；logits KD 在 `utils.DistillKL`。
- `models/__init__.py` 中的 `PolicyTrans` 是 agent，不是学生或教师 backbone。
- `setting.py` 的路径只用于多教师学生脚本，baseline 不需要它。

