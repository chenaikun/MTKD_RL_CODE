# 数据、损失和辅助文件详解

## 1. `dataset/cifar100.py` L1-L231

### 1.1 文件职责

该文件负责：

- CIFAR-100 训练/测试预处理；
- 标准 Dataset；
- 蒸馏常用 index、contrastive sample 变体；
- DataLoader 构造。

主学生训练使用 `get_cifar100_dataloaders()`。

### 1.2 导入和常量 L1-L17

```text
torchvision.datasets.CIFAR100  原始数据集
torchvision.transforms         图像增强
PIL.Image                      把 numpy 图像转 PIL
DataLoader                     批处理
```

L9-L17 的 mean/std 被注释，实际标准化常量写在 loader 函数中。

### 1.3 `get_data_folder()` L20-L30

返回历史作者机器上的默认目录：

```python
/home/zhl/workspace/dataset/CIFAR100
```

如果目录不存在会创建它。主训练入口通常传入 `--data`，所以不应依赖此默认路径。

### 1.4 `CIFAR100BackCompat` L32-L51

为旧版 torchvision 提供兼容属性：

```text
train_labels -> targets
test_labels  -> targets
train_data   -> data
test_data    -> data
```

### 1.5 `CIFAR100Instance` L53-L70

`__getitem__` 返回：

```text
image, target, dataset_index
```

用于需要样本索引的蒸馏方法。

### 1.6 `get_cifar100_dataloaders()` L73-L117

```text
L78-L83 训练增强：
        RandomCrop(32,padding=4)
        RandomHorizontalFlip
        ToTensor
        Normalize
L84-L87 测试预处理：
        只 ToTensor + Normalize
L89-L99 is_instance=True 时使用 CIFAR100Instance，否则原始 CIFAR100。
L100-L103 shuffle=True 的训练 DataLoader。
L105-L112 shuffle=False 的测试 DataLoader。
L114-L117 按 is_instance 返回二元或三元结果。
```

主训练实际把测试集作为每 epoch 验证集使用，并在 test 上保存 best checkpoint。这是模型选择协议的一部分。

### 1.7 `CIFAR100InstanceSample` L120-L188

该 Dataset 为对比蒸馏保存正样本和负样本索引：

```text
L129-L133 k、mode、是否采样、采样比例。
L134-L146 按类别建立正样本集合。
L141-L146 建立每个类别的负样本池。
L151-L154 可对负样本池做百分比裁剪。
L159-L188 __getitem__：
        读图像和标签；
        应用 transform；
        不采样时返回 img,target,index；
        采样时生成正样本和 k 个负样本索引。
```

当前 MTKD-RL 不调用此 Dataset。

### 1.8 `get_cifar100_dataloaders_sample()` L190-L231

与普通 loader 类似，但训练集使用 `CIFAR100InstanceSample`，测试 batch 和 worker 取训练值的一半。

## 2. `dataset/base.py` L1-L28

可选 NVIDIA DALI 封装：

```text
L3     导入 DALIGenericIterator。
L5     定义 DALIDataloader。
L6-L11 保存 size、batch size、label 设置和输出名称。
L13-L19 __next__：
        第一次 batch 先返回缓存；
        否则调用父类迭代器；
        根据 onehot_label 返回 [data,label]。
L22-L28 __len__ 按 size 和 batch size 计算批次数。
```

当前学生训练默认 `dali=None`，CIFAR loader 不使用该文件。

## 3. `distiller_zoo/feature_mse_mtkd_rl.py` L1-L43

### 3.1 `FeatureMSELoss` L6-L15

```text
L8-L9   初始化 nn.Module。
L11-L14 把学生和教师特征 flatten 成 [B,D]；
        计算每个样本的均方误差；
        返回 [B]，不立即做 batch mean。
```

调用方通常再 `.mean()`。

### 3.2 `ChannelNorm` L18-L25

把 `[N,C,H,W]` reshape 为 `[N,C,HW]`，对最后一维 softmax，得到每个通道的空间概率分布。

### 3.3 `FeatureKLLoss` L28-L43

```text
L29-L33 保存温度、构造空间 KL。
L35-L39 对学生和教师特征除以温度；
        沿通道内空间位置 softmax；
        学生对数概率。
L41     计算每个样本的 KL。
L43     乘温度平方。
```

这是 feature-map KL，不是分类 logits 的 `DistillKL`。

## 4. `utils.py`

### 4.1 参数和 FLOPs

```text
L15-L16 cal_param_size：累加参数 number of elements。
L19-L39 measure_layer：估计 Conv2d 和 Linear 的 multi-adds。
L41-L42 is_leaf：无子模块视为 leaf。
L45-L48 should_measure：当前实现等价于 is_leaf。
L50-L81 cal_multi_adds：
        用临时零输入临时替换 leaf.forward；
        前向后恢复原 forward；
        返回全局 count_ops。
```

FLOPs 统计是近似实现，不覆盖所有层类型。

### 4.2 `AverageMeter` L85-L106

```text
reset: val/avg/sum/count 清零
update: 累加 value*n，按样本数求平均
__str__: 格式化显示
```

所有日志中的 Loss 和 Accuracy 都是累计平均。

### 4.3 `correct_num()` L109-L121

```text
L111-L112 最大 top-k 和 batch size。
L114 取预测的类别索引。
L115 与 target 比较。
L117-L120 返回每个 k 的正确样本数。
```

注意它返回正确数量，不是百分比；调用方自行除以 total。

### 4.4 `DistillKL` L124-L137

```text
L126-L128 保存温度。
L130-L132 学生对数 softmax、教师 softmax。
L133-L134 unreduce=True 时逐样本计算 KL 之和，乘 T²。
L135-L136 普通模式用 batchmean，乘 T²。
```

学生 logits 不再单独乘温度，因为 `log_softmax(y_s/T)` 已处理。

### 4.5 `adjust_lr()` L141-L151

```text
L143-L146 multistep：init_lr * 0.1^(超过 milestone 数)。
L147-L148 cosine：按 epoch 余弦衰减。
L148-L149 写入 optimizer。
L151 返回当前 lr。
```

注意 `return cur_lr` 位于第一组参数的循环体内部；只有一组参数时没有影响，多个 param group 时会提前返回。

### 4.6 关系和 DIST

```text
L155-L161 cosine/pearson relation
L164-L169 inter/intra class relation
L172-L185 DIST KD 模块
```

DIST 定义在代码中，但当前 AVER/MTKD-RL 没有使用。

### 4.7 `set_logger()` L188-L205

```text
创建 logger；
设置 INFO；
同时添加文件 Handler 和控制台 Handler；
返回 logger。
```

同进程多次调用可能重复添加 Handler。

## 5. `helper/util.py` L1-L169

### 5.1 `LAYER` L7-L19

不同 backbone 的层索引列表，历史蒸馏辅助代码使用。

### 5.2 `unique_shape()` L23-L31

保留首次出现的 feature shape，并给每个输入 shape 一个唯一编号。

### 5.3 学习率函数

```text
L34-L40 adjust_learning_rate_new
        从 LUT 中找第一处 max_epoch > epoch 的 lr。
L42-L48 adjust_learning_rate_cifar
        根据超过的衰减列表计算 step 数；
        lr = initial * decay_rate^steps。
L50-L64 adjust_learning_rate
        每 30 epoch 衰减 10 倍；
        前 5 epoch 做线性 warmup。
```

教师训练主路径调用 `adjust_learning_rate_cifar()`。

### 5.4 `AverageMeter` L67-L81

功能与顶层 `utils.AverageMeter` 相同，但输出格式略有区别。

### 5.5 `accuracy()` L84-L97

```text
topk 预测；
pred 转置；
与 target 广播比较；
返回每个 k 的平均百分比。
```

### 5.6 `accuracy_list()` L100-L135

先平均多个模型的 logits，计算 top-k；对 top-1 另有跨模型投票分支。该函数当前主流程未使用。

### 5.7 JSON 工具 L138-L157

```text
save_dict_to_json 写 indent=4 JSON
load_json_to_dict  读取 JSON
```

### 5.8 `reduce_tensor()` L160-L164

分布式 all_reduce 求和；world_size > 1 时求平均。

## 6. `helper/loops.py` L1-L141

### 6.1 `train_vanilla()` L15-L75

```text
L19-L25 模型 train，建立时间、Loss、Top-1/Top-5 meter。
L27 计算 batch 数，支持 DALI。
L30 遍历数据。
L31-L36 ImageNet 使用按 step warmup；读取普通或 DALI batch。
L38 更新数据耗时。
L40-L44 输入/标签搬 GPU。
L47-L49 前向和 CE。
L52-L53 精度。
L55-L56 时间更新。
L59-L61 zero_grad、反向、optimizer step。
L64-L73 周期打印。
L75 返回 epoch 平均指标。
```

### 6.2 `validate()` L78-L141

```text
L81-L89 创建 meter、eval、计算 batch 数。
L91 no_grad。
L93-L108 逐 batch 搬数据、前向、CE。
L112-L114 更新 Top-k。
L120-L128 周期打印。
L130-L139 distributed 时归约求和和计数。
L141 普通模式返回 Top-1、Top-5、Loss。
```

## 7. `helper/pretrain.py` L1-L94

历史预训练/初始化蒸馏工具。主入口 `train_baseline.py`、`train_student_avg.py`、`train_student_rl.py` 都没有导入它。

核心：

- L11 定义 `init()`；
- L12-L14 教师/学生 eval，只训练 `init_modules`；
- L21-L33 按模型和蒸馏类型设置 LR 和 optimizer；
- L36-L84 逐 epoch 前向、类型相关初始化 loss、反向；
- L89-L94 记录日志。

支持的初始化类型包括 `abound`、`factor`、`fsp` 和 `crd` 数据分支。当前方法不使用。

## 8. `README.md`

主要描述：

- Ubuntu、Python、CUDA 和安装；
- CIFAR-100 准备；
- 单教师训练；
- 修改 `setting.py`；
- AVER 训练；
- MTKD-RL 训练；
- dynamic 开关的额外表格。

README 中的示例路径不是实际 checkpoint；必须换成本机路径。

## 9. `requirements.txt`

包含 Torch、torchvision、TensorBoard 等实际依赖，也包含与当前 CIFAR 实验无关的 TensorFlow/Keras、DALI、CUDA 扩展等包。

建议在已有 PyTorch 环境中只补缺失包，避免直接安装整个文件导致 PyTorch 降级。

