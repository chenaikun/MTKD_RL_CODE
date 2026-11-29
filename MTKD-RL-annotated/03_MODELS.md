# 模型文件详解

## 1. 统一模型接口

所有 backbone 通过 `models/__init__.py` 的 `model_dict` 创建。分类模型应支持：

```python
output = model(x)
features, logits = model(x, is_feat=True)
```

多教师蒸馏依赖以下约定：

```text
features[-1]  pooled embedding，用于师生相似度和 agent state
features[-2]  spatial feature map，用于 feature KD
logits        最终分类输出
```

不同 backbone 的 feature 数量不完全相同，但当前代码默认最后的两个元素遵循上述约定。

## 2. `models/__init__.py` L1-L45

```text
L1-L2   导入 ResNet 系列和 resnet8x4_double。
L3      导入 WideResNet 系列。
L4      导入 CIFAR VGG 系列。
L5      导入 MobileNetV2。
L6      导入 ShuffleNetV1。
L7      导入 ShuffleNetV2 及 0.5x 变体。
L8      导入 RegNetX/RegNetY。
L9      导入 Policy/PolicyTrans。
L11-L45 构造 model_dict：
        字符串模型名 -> 构造函数。
```

注册表是命令行 `--model`、`--arch`、`--teacher-name-list` 解析名称的唯一入口。新增模型必须同时：

1. 在对应模型文件中实现构造函数；
2. 在 `__init__.py` 导入；
3. 加入 `model_dict`；
4. 如果是教师，再加入 `setting.py`。

## 3. `models/resnet.py`

### 3.1 文件结构

```text
L1-L13   导入。
L19-L22  conv3x3 工具。
L25-L58  BasicBlock。
L61-L101 Bottleneck。
L104-L218 ResNet 主体。
L221-L263 不同深度/宽度工厂函数。
L265-L273 自测代码。
```

### 3.2 `conv3x3()` L19-L22

构造 3×3、无 bias 卷积。bias 由随后 BN 提供。

### 3.3 `BasicBlock` L25-L58

```text
__init__
    conv1: 3x3
    bn1
    relu
    conv2: 3x3
    bn2
    downsample

forward
    identity = x
    residual = conv1(x) -> bn1 -> relu -> conv2 -> bn2
    必要时变换 identity
    相加后 ReLU
    is_last 时额外返回 ReLU 前特征 preact
```

`preact` 用于需要 BN/ReLU 前特征的蒸馏。

### 3.4 `Bottleneck` L61-L101

三层残差结构：

```text
1x1 降维
3x3 空间卷积
1x1 升维
```

当 `is_last=True` 时，同时返回 ReLU 前特征。

### 3.5 `ResNet` L104-L218

```text
__init__ L106-L136
    根据 depth 选择 BasicBlock 或 Bottleneck；
    conv1 + bn1 + relu；
    layer1/layer2/layer3；
    avgpool；
    fc。

_make_layer L138-L153
    构造残差层，第一块根据 stride 做下采样。

get_feat_modules L155-L163
    返回逐层模块，供历史蒸馏代码使用。

distill_seq L165-L175
    返回 layer1/layer2/layer3 和“pool+flatten+fc”。

get_bn_before_relu L177-L189
    定位特定层的最后一个 BN。

forward L191-L218
    逐层保存 f0...f4；
    f4 是池化后的 embedding；
    fc 得到 logits；
    is_feat=True 返回 feature list 和 logits；
    preact=True 返回每层 ReLU 前特征；
    is_lr_adaptive=True 额外返回池化空间特征。
```

### 3.6 工厂函数 L221-L263

```text
resnet8      depth=8
resnet14     depth=14
resnet20     depth=20
resnet32     depth=32
resnet44     depth=44
resnet56     depth=56
resnet110    depth=110
resnet8x4    宽度 [32,64,128,256]
resnet110x2  宽度 [16,32,64,128]
resnet8x4_double 宽度 [64,128,256,512]
resnet32x4   宽度 [32,64,128,256]
resnet20x4   宽度 [32,64,128,256]
```

当前教师的 `resnet32x4` 来自 L259-L260。

## 4. `models/wrn.py`

### 4.1 文件结构

```text
L1-L4   导入。
L12-L18 Flatten。
L20-L45 BasicBlock。
L48-L60 NetworkBlock。
L63-L147 WideResNet。
L150-L187 工厂函数。
L190-L198 自测代码。
```

### 4.2 `Flatten` L12-L18

把 `[B,C,H,W]` 展平为 `[B,C*H*W]`。

### 4.3 `BasicBlock` L20-L45

WideResNet 的两层 3×3 残差块，支持 dropout。最后一个 block 返回：

```text
out     ReLU 后特征
preact  ReLU 前特征
```

### 4.4 `NetworkBlock` L48-L60

构造由多个 BasicBlock 组成的 stage。最后一块向上一层同时返回 preact。

### 4.5 `WideResNet` L63-L147

```text
L66     通道宽度 [16,16w,32w,64w]。
L71-L78 conv1+block1+block2+block3。
L80-L84 BN、ReLU、FC、AvgPool。
L86-L94 初始化卷积、BN 和 FC。
L96-L102 返回 feature 模块。
L104-L109 定位每 stage 的 BN。
L111-L123 历史蒸馏序列。
L125-L147 forward：
        f0=conv1
        f1/f2/f3 为三个 stage 输出
        最后 BN+ReLU 得 f3
        平均池化得 f4 embedding
        fc 得 logits
        is_feat=True 返回 [f0..f4], logits
```

教师的 `wrn_28_4` 是 depth=28、widen_factor=4。

## 5. `models/regnet.py`

### 5.1 文件结构

```text
L1-L10  导入。
L12-L25 SE 模块。
L28-L70 RegNet Block。
L74-L167 RegNet 主体。
L170-L203 工厂函数。
L205-L213 自测代码。
```

### 5.2 `SE` L12-L25

```text
全局平均池化
1x1 压缩
ReLU
1x1 恢复
Sigmoid
与原特征逐通道相乘
```

只有 RegNetY 使用 SE；RegNetX 的 `se_ratio=0`。

### 5.3 `Block` L28-L70

ResNet bottleneck 风格：

```text
1x1 + BN + ReLU
grouped 3x3 + BN + ReLU
可选 SE
1x1 + BN
shortcut
残差相加
```

最后一个 block 返回 ReLU 前特征。

### 5.4 `RegNet` L74-L167

```text
构造四组 stage；
conv1 将 3 通道升到 64；
四组 stage 由 depth/width/stride 配置；
自适应全局池化；
linear 分类。

forward：
    f0 = conv1+bn+relu
    f1/f2/f3 分别为 stage 输出
    f4 = pooled embedding
    logits = linear(f4)
```

### 5.5 工厂函数

```text
RegNetX_200MF:
    depths [1,1,4,7]
    widths [24,56,152,368]
    group_width 8
    se_ratio 0

RegNetX_400MF:
    depths [1,2,7,12]
    widths [32,64,160,384]
    group_width 16
    se_ratio 0

RegNetY_400MF:
    与 RegNetX_400MF 相同，但 se_ratio=0.25
```

## 6. `models/ShuffleNetv2.py`

### 6.1 文件结构

```text
L9-L18   ShuffleBlock。
L21-L28  SplitBlock。
L31-L61  BasicBlock。
L64-L99  DownBlock。
L102-L162 ShuffleNetV2。
L165-L193 宽度配置。
L196-L218 工厂函数。
L221-L229 自测代码。
```

### 6.2 `ShuffleBlock` L9-L18

把 `[N,g,C/g,H,W]` 置换为 `[N,C/g,g,H,W]` 后恢复成 `[N,C,H,W]`，实现跨组通道交换。

### 6.3 `SplitBlock` L21-L28

按比例把通道分成两支。

### 6.4 `BasicBlock` L31-L61

ShuffleNetV2 的基本特征复用块：

```text
上一块保留一半通道；
另一半经过 1x1、3x3 depthwise、1x1；
拼接；
channel shuffle。
```

最后一块同时返回 preact。

### 6.5 `DownBlock` L64-L99

两支下采样，拼接后 channel shuffle，把空间尺寸降低一半、通道升到目标宽度。

### 6.6 `ShuffleNetV2` L102-L162

```text
conv1 1x1
layer1/layer2/layer3
conv2 1x1
avg_pool(4)
linear
```

forward 返回：

```text
[f0,f1,f2,f3,f4], logits
```

当前学生 `ShuffleV2` 对应 `net_size=1`。

## 7. `models/ShuffleNetv1.py`

### 7.1 文件结构

```text
L9-L18   ShuffleBlock
L21-L53  Bottleneck
L56-L115 ShuffleNet
L118-L124 ShuffleV1 工厂
L127-L138 自测
```

与 V2 的差异：

- 使用分组 1×1 卷积；
- Basic unit 采用 residual/stride 分支；
- 特征返回约定仍为 `[f0,f1,f2,f3,f4], logits`。

当前复现实验不以 ShuffleV1 为主，但可作为学生或对比模型。

## 8. `models/mobilenetv2.py`

### 8.1 文件结构

```text
L15-L20 conv_bn
L23-L28 conv_1x1_bn
L31-L61 InvertedResidual
L64-L178 MobileNetV2
L181-L183 mobilenetv2_T_w
L186-L190 工厂函数
L192-L200 自测
```

### 8.2 `InvertedResidual`

标准 MobileNetV2 倒残差：

```text
可选 1x1 扩张
3x3 depthwise
1x1 降维
可选残差
```

### 8.3 `MobileNetV2`

```text
stem conv
多个 InvertedResidual stage
1x1 输出卷积
avgpool
linear
```

forward 返回 `features` 和 `logits`。`mobilenet(num_classes)` 创建 1.0 宽度的 MobileNetV2。

## 9. `models/vgg.py`

### 9.1 文件结构

```text
L19-L147 VGG
L150-L207 多种 VGG 工厂
L210-L228 自测
```

### 9.2 `VGG`

输入特征列表由 conv stage 和 maxpool 配置生成。主体：

```text
多个 conv + BN + ReLU + pool stage
全局空间池化
fc
```

forward 的 `features` 保存每个 stage 输出，最后元素约定仍为 embedding。

### 9.3 工厂

```text
vgg8 / vgg8_bn
vgg11 / vgg11_bn
vgg13 / vgg13_bn
vgg16 / vgg16_bn
vgg19 / vgg19_bn
```

`model_dict` 主要注册 BN 版本。

## 10. `models/util.py`

### 10.1 文件结构

```text
L14-L81  参数量和 FLOPs 统计。
L88-L115 ConvReg。
L118-L129 Regress。
L131-L159 CalWeight。
L161-L181 TransFeat。
L184-L211 AAEmbed。
L214-L239 Embed。
L244-L252 LinearEmbed。
L255-L268 MLPEmbed。
L271-L280 Normalize。
L283-L289 Flatten。
L292-L326 PoolEmbed。
```

### 10.2 `ConvReg` L88-L115

用于 FitNet 风格空间特征回归：

```text
根据学生和教师特征尺寸选择：
stride=2 卷积
转置卷积
自适应卷积核
普通 3x3
```

然后 BN + 可选 ReLU。

### 10.3 `Regress` L118-L129

向量特征线性回归：

```text
flatten -> Linear -> ReLU
```

当前主训练使用 `TransFeat`，不是单独的 `Regress`。

### 10.4 `CalWeight` L131-L159

为每个教师创建 Embed，并可调用教师的 `distill_seq()`。这是历史多教师特征方法，不属于当前主入口。

### 10.5 `TransFeat` L161-L181

当前学生蒸馏最关键的特征转换器。

```text
__init__:
    学生特征通道数；
    每个教师 features[-2] 的 shape；
    为每个教师创建一个 Embed。

forward:
    s_H = 学生特征图高度；
    t_H = 教师特征图高度；
    学生图大于教师时自适应平均池化；
    学生图小于教师时双线性插值；
    每路通过独立 1x1 Conv+BN+ReLU；
    返回与教师一一对应的特征列表。
```

重要副作用：循环中会更新局部变量 `feat_s`，后续教师会使用前一路已经缩放后的学生特征。不同教师分辨率组合时需确认这是否符合预期。

### 10.6 `AAEmbed`

空间自注意力 + average/max pooling 的嵌入。

### 10.7 `Embed` L214-L239

默认转换是：

```text
1x1 Conv
BN
ReLU
```

如果 `convs=True`，使用 1x1、3x3、1x1 的小型转换网络。

### 10.8 `LinearEmbed` / `MLPEmbed`

先 flatten，再线性或两层 MLP。

### 10.9 `Normalize`

沿通道做 L2 normalization，并可指定 power。

### 10.10 `PoolEmbed`

把多个特征层插值到指定空间尺寸，池化、拼接、BN、FC；历史工具，非当前主路径。

## 11. 当前教师和学生实例

```text
教师：
RegNetY_400MF
RegNetX_400MF
resnet32x4
wrn_28_4

学生：
ShuffleV2

agent：
PolicyTrans

特征转换：
TransFeat
```

