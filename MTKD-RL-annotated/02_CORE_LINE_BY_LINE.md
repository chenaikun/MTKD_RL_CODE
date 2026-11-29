# 入口与核心训练代码逐行说明

本文件按执行顺序解释所有主要入口和核心循环。连续的多行 Python 表达式按同一逻辑语句解释；循环体、条件、损失项和参数更新逐行说明。

## 1. `setting.py`

```text
L1-L2  空行。
L3     教师网络配置说明。
L4     teacher_model_path_dict 字典开始。
L5     教师名称 RegNetY-400MF 对应的 checkpoint 路径。
L6     教师名称 RegNetX-400MF 对应的 checkpoint 路径。
L7     resnet32x4 教师 checkpoint 路径。
L8     resnet110x2 教师 checkpoint 路径。
L9     wrn_28_4 教师 checkpoint 路径。
L10-L13 其他 ImageNet backbone 的预训练权重路径。
L14    字典结束。
```

学生入口不会读取所有条目，只会根据 `--teacher-name-list` 查找对应名称。因此当前 CIFAR 实验实际需要：

```text
RegNetY_400MF
RegNetX_400MF
resnet32x4
wrn_28_4
```

路径必须是运行机器上的绝对路径或当前工作目录可解析的相对路径。

## 2. `models/policy.py`

### 2.1 `Policy`

```text
L1-L3   导入 PyTorch、nn 和 functional。
L5      公开导出 Policy 和 PolicyTrans。
L7      Policy 继承 nn.Module。
L8      构造参数：输入维度和教师数量。
L9      初始化父类。
L11-L16 两层 MLP：
        Linear(input_size, 128)
        ReLU
        Linear(128, teacher_num)
        Sigmoid
L18-L20 forward 生成 (0,1) 范围的教师权重。
```

这个类在主训练路径中基本不使用。当前真正使用 `PolicyTrans`。

### 2.2 `PolicyTrans`

```text
L23     定义策略网络。
L24     参数：每个教师的 state 维度列表、教师数量、是否 dynamic。
L25     初始化 nn.Module。
L26     保存教师数量。
L28-L31 记录所有教师 state 的总拼接维度。
L33-L35 一个 128 维共享编码器：
        Linear(total_input, 128, bias=False)
        ReLU
L36     输出 logits 蒸馏权重的线性头。
L37     输出 feature 蒸馏权重的线性头。
L39-L40 构造 sigmoid 和 softmax；主 forward 使用 softmax。
L41     构造平均池化，但 forward 中没有使用它。
L43     保存 dynamic 开关。
L44-L46 dynamic 为真时，分别学习三路 logit/feature 权重融合系数。
L48     forward 接收 agent_state。
L49     解包四组状态：
        teacher_infos
        t_ces
        t_s_logit_div
        t_s_feat_div
L51     根据教师 CE 构造置信度权重：
        (1 - softmax(teacher_CE)) / (M - 1)
        教师 CE 越低，权重越高。
L52     将师生 logits KL 归一化为教师权重。
L53     将师生 feature 相似度归一化为教师权重。
L55     将各教师状态沿特征维拼接。
L56     共享 state encoder。
L57     policy 生成的 logit 教师权重。
L58     policy 生成的 feature 教师权重。
L60-L64 dynamic 分支：
        对三路权重系数做 softmax；
        将生成权重、CE置信度权重、KL权重按可学习系数加权融合。
L65-L67 非 dynamic 分支：
        三路权重直接等权平均。
L70     返回 logit 权重和 feature 权重。
```

关键限制：

- 输入总维度由教师数量和网络结构固定。
- 同一个 agent 不能直接用于不同教师数量。
- 教师拼接顺序会影响全连接层。
- 输出概率按教师维 softmax，因此每位样本的权重和为 1。

## 3. `train_student_avg.py`

### 3.1 参数区

```text
L1-L20  通用、分布式、数据集和 torchvision 导入。
L23     从 train_loops 导入 train_avg 和 test。
L24     TensorBoard writer。
L25     导入模型注册表。
L26     导入教师 checkpoint 字典。
L27     导入 CIFAR-100 loader。
L28     导入日志函数。
L29     导入特征回归器和 TransFeat。
L32-L98 argparse 参数定义：
        --data               数据目录
        --arch               学生结构
        --workers            数据加载线程数
        --epochs             总 epoch
        --batch-size         总 batch
        --world-size/rank    分布式参数
        --seed               随机种子
        --feat-weight        特征 KD 权重
        --milestones         LR 衰减点
        --init-lr            初始 LR
        --feat-kd            mse 或 kl
        --kd-T               logits KD 温度
        --checkpoint-dir     输出根目录
        --teacher-name-list  教师名称列表
        --dataset/trial      数据集名称和实验名
```

其中 `--ce-weight` 和 `--kd-weight` 虽然定义，但 `train_avg()` 没有使用。

### 3.2 `main()`

```text
L105 进入主函数。
L106 解析命令行。
L107 拼接教师名称字符串。
L109 记录教师数量。
L111 构造模型名。
L113-L116 加入时间戳，得到本次运行目录名。
L118-L120 创建实验目录。
L121-L126 rank 0 建立文本 logger 并记录参数。
L126-L135 设置 Python NumPy/PyTorch 随机种子；如果指定 seed，则启用确定性 cuDNN。
L137-L139 检查是否指定单 GPU。
L141-L145 处理环境变量形式和 distributed 标志。
L147-L152 获取 GPU 数量和每个节点的 GPU 数。
L155-L159 multiprocessing distributed 时 spawn；否则直接 main_worker。
```

### 3.3 `get_feat_trans()`

```text
L162 定义函数。
L163 学生切 eval。
L164-L165 no_grad 下输入随机张量，取得学生 features 和 logits。
L166 记录学生 features[-2] 的 shape。
L167 用学生特征 shape 和教师特征 shape 列表构造 TransFeat。
```

随机探针只用于确定维度，不参与训练。

### 3.4 `main_worker()`

```text
L169 定义工作进程。
L171 保存 gpu 编号。
L173-L174 打印使用 GPU。
L176-L183 distributed 初始化。
L186-L193 `load_teacher`：
        按教师名称创建模型；
        加载 checkpoint 的 `model` 字段；
        切 eval；
        冻结所有参数。
L196-L201 `load_teacher_list`：
        按 teacher_name_list 顺序加载教师。
L203-L211 `get_teacher_feat_dims`：
        用随机输入探测每个教师 features[-2] 的 shape。
L214-L215 CIFAR 固定 100 类、32x32。
L217 加载教师。
L220 创建学生模型。
L222-L227 如果提供 resume，则加载学生模型和起始 epoch。
L230 记录教师 feature shape。
L232 构造 TransFeat。
L235-L260 分布式或 DataParallel 包装。
L262-L270 选择 evaluation device。
L275-L279 构造 CE 和 logits KD criterion。
L281-L286 学生 + TransFeat 共用 SGD 优化器。
L289-L291 加载训练和测试 DataLoader。
L294-L300 测试每个教师并记录教师精度。
L302-L324 逐 epoch：
        train_avg 训练；
        test 评估；
        保存当前模型和最佳模型。
L327-L335 训练结束后重新加载 best checkpoint，再测试一次。
```

状态字典中的重要字段：

```text
epoch       最后一个保存 epoch（代码重复赋值，最终为 0-based）
arch        学生结构名称
model       student state_dict
acc         当前保存 epoch 的测试 Top-1
optimizer   SGD 状态
```

### 3.5 `train_loops.train_avg()`

```text
L76-L77 函数定义。
L79-L82 创建总 loss、CE loss、KD loss、feature loss 的 AverageMeter。
L84-L86 初始化 Top-1/Top-5 正确数和总样本数。
L88 根据 epoch 调整学生学习率。
L90-L92 启动计时并取出 criterion。
L94 学生 train mode。
L96 遍历训练集 batch。
L98-L99 输入和标签搬 GPU。
L101 清空梯度。
L103 学生 forward，取得所有特征和 logits。
L104 只把 features[-2] 送入 TransFeat，得到每个教师对应的特征图列表。
L106-L108 创建教师 logits/feature/embedding 列表。
L109-L119 no_grad 下依次运行教师：
        只保存 logits、features[-2]、features[-1]；
        教师不产生梯度。
L121 学生 CE loss。
L123-L126 对每个教师计算 logits KL，然后除以教师数。
L129-L132 根据参数选择 MSE 或 channel-KL 特征损失。
L134-L136 对每个教师计算特征损失，然后除以教师数。
L137 乘 feat_weight，默认 5。
L139 总损失 = CE + KD + Feature。
L140-L141 backward 和 SGD step。
L143-L146 更新 4 个 loss 统计器。
L148-L151 更新 Top-1/Top-5 正确数。
L153-L158 按 rank 打印 batch 统计。
L160-L175 计算 epoch 平均准确率并写日志。
```

AVER 的含义是“教师损失等权平均”，不是先平均教师 logits。代码平均的是每个教师对应的 KL 和 feature loss。

## 4. `train_student_rl.py`

### 4.1 顶层参数

代码与 `train_student_avg.py` 高度相似，区别是：

```text
L23     导入 train 而不是 train_avg
L81     增加 --dynamic
L94     增加 --agent-step，默认 1000
```

### 4.2 `get_agent()`

```text
L164 定义函数。
L165 教师数。
L166 随机 CIFAR 输入。
L167-L170 初始化 logits 维度、feature 维度和每个教师 state 维度。
L171-L176 遍历教师：
        探测 logits 维度；
        探测 features[-1] embedding 维度；
        保存 features[-2] shape；
        每个教师 state 维度 =
            embedding 维度 + 类别数 + 3 个标量。
L178 创建 PolicyTrans。
L179 返回 agent 和教师 feature shape。
```

三个标量分别是：

```text
feature cosine similarity
student-teacher logits KL
teacher CE
```

### 4.3 `get_feat_trans()`

与 AVER 入口相同：用随机学生输入确定 `features[-2]` 形状，再构造 TransFeat。

### 4.4 `main_worker()`

```text
L206-L221 教师加载与 AVER 相同。
L223-L228 CIFAR/ImageNet 类别数和输入尺寸。
L230 加载教师。
L233 创建学生。
L236-L240 可选 resume。
L243-L244 创建 agent。
L246-L247 创建 TransFeat。
L249-L279 GPU/DataParallel/DDP 包装。
L294-L306 创建 CE、KL、学生优化器、agent 优化器。
L309-L323 加载数据，测试四个教师，逐 epoch 调用 train。
L326-L344 保存当前/最佳学生模型。
L347-L355 重载最佳 checkpoint 并测试。
```

注意：代码保存学生，但没有保存 `agent` 和 `feat_trans`。因此不能从现有 checkpoint 完整恢复 RL 训练过程。

### 4.5 `train_loops.get_actions()`

```text
L18 定义函数。
L19 取 batch。
L20 取教师数量。
L21 每个样本随机抽取一个教师索引。
L22 将索引转成 one-hot。
L23 agent_pred >= 0.5 二值化为 actor action。
L24 检测哪些样本没有任何教师被选中。
L25 如果全零，则用随机 one-hot 补一个教师。
L26 返回二值 action。
```

这个函数定义了离散 action 规则，但主 MTKD-RL 训练路径没有调用它。

### 4.6 `train_loops.train_agent()`

```text
L29 定义 agent 更新函数。
L30 将 agent 切 train。
L31 创建 agent loss meter。
L33 逐 batch 遍历 episode history。
L35 用保存 state 重新计算 agent 输出。
L36 清空 agent gradient。
L38 创建与 agent 输出同形状的全 1 label。
L39 对 logits 权重执行 reward 加权 BCE。
L40 对 feature 权重执行 reward 加权 BCE。
L41 两个 BCE 相加。
L42-L43 backward 和 optimizer step。
L45 更新统计器。
L47-L48 rank 0 记录 agent loss。
```

需要重点注意：这里的 `actions` 参数只用于 batch size 统计，实际没有被当作标签。agent 实际是在向“全 1 输出”学习，reward 只是样本权重。这不等价于标准策略梯度。

### 4.7 `train_loops.get_agent_state()`

```text
L50 定义状态构造函数。
L51-L55 对每个 TransFeat 输出特征图做全局平均池化，得到学生 embedding。
L57-L69 对每个教师执行：
        学生和教师 embedding 余弦相似度；
        logits KL；
        教师相对标签的 CE；
        将 [cos, KL, CE, teacher_embedding, teacher_logits] 拼接；
        对 teacher_info detach。
L70 将教师 CE 拼成 [B, M]。
L71 将 logits KL 拼成 [B, M]。
L72 将 feature similarity 拼成 [B, M]。
L73 返回四元组状态。
```

拼接顺序与 `get_agent()` 中 `feature[-1] + logits + 3` 的维度计算一致。

### 4.8 `train_loops.train()`

```text
L179-L180 函数定义。
L182-L185 四个 loss meter。
L187-L190 Top 正确数和总样本数。
L191 调整学生 LR。
L194-L198 取 criterion，学生 train，agent eval。
L199-L202 初始化 episode history。
L204 遍历 batch。
L206-L207 数据搬 GPU。
L209 清空学生梯度。
L211-L212 学生 forward + TransFeat。
L214-L216 初始化教师输出列表。
L217-L233 no_grad 教师 forward，保存 logits、feature、embedding。
L235 构造 agent state。
L237 将 state 保存到 episode history。
L239-L240 agent eval 后输出两组教师权重。
L241-L243 第一 epoch 强制全 1 权重。
L244-L245 detach 权重，学生不通过权重更新 agent。
L247-L248 保存 logit/feature action。
L250-L253 每 10 batch 记录第一样本的教师权重。
L255 学生 CE。
L257-L259 对每位教师计算 weighted KL 并求和。
L262-L265 选特征损失。
L267-L268 对每位教师计算 weighted feature loss 并求和。
L270 特征损失乘 feat_weight。
L272-L274 总 loss、backward、student step。
L277-L282 计算样本级 CE、KD、feature loss，形成混合 reward。
L283 reward = 负损失。
L284-L286 在当前 batch 上标准化 reward。
L287 detach reward。
L288 将负 reward 截断为 0。
L290 保存 reward。
L293-L301 更新训练指标。
L303-L308 打印 batch。
L309-L314 达到 agent_step 时更新 agent 并清空历史。
L317-L332 epoch 末计算/记录训练指标。
L333-L334 若仍有未更新的历史，在 epoch 末更新 agent。
```

与论文式 reward 的主要差异见 `05_RUNBOOK_AND_PITFALLS.md`。

### 4.9 `train_loops.test()`

```text
L337 定义测试函数。
L338-L341 创建 loss 和 Top-k 统计器。
L343 切 eval。
L344 no_grad。
L345 遍历测试集。
L347-L348 数据搬 GPU。
L349 学生 forward，取得 features/logits。
L350-L351 CE。
L353 更新 loss。
L355-L358 更新 Top-1/Top-5。
L360-L362 可选打印 batch 测试进度。
L364-L365 计算最终 Top-1/Top-5。
L367-L369 rank 0 记录测试结果。
L370 返回 Top-1。
```

## 5. `train_baseline.py`

### 5.1 `parse_option()`

```text
L20-L87 定义和解析教师训练参数。
L25-L30 基本参数、batch、worker、epoch、GPU。
L33-L37 优化参数。
L40-L43 模型、数据集、数据路径、checkpoint 根路径。
L45-L46 trial、DALI 选项。
L49-L55 多进程分布式参数。
L57 完成解析。
L60-L61 MobileNet/Shuffle 使用更小学习率 0.01。
L65-L66 教师模型和 TensorBoard 输出目录。
L68-L71 将字符串衰减 epoch 转为整数列表。
L74-L75 构造实验 model_name。
L79-L85 创建 tensorboard 和模型输出目录。
L87 返回 opt。
```

### 5.2 `main_worker()`

```text
L113-L116 GPU 编号、全局最佳精度。
L118-L119 打印 GPU。
L121-L126 多进程 distributed 初始化。
L128-L133 根据数据集决定类别数。
L135 依据 model_dict 创建教师模型。
L136-L140 SGD + CE。
L142-L167 GPU/DataParallel/DDP 处理。
L169-L173 加载 CIFAR-100 DataLoader。
L176 开始 epoch 循环。
L178-L179 根据衰减点调整 LR。
L183-L184 训练。
L186-L189 distributed 时归约训练指标。
L191-L192 记录训练指标。
L194 验证。
L196-L198 DALI 时重置迭代器。
L200-L222 记录验证结果，刷新 best_acc，保存模型和 JSON。
L224-L226 记录最终最佳精度。
```

## 6. 行号维护建议

今后修改代码时，先保存原始副本，再用：

```bash
git diff --no-index ../MTKD-RL train_baseline.py
```

或使用 diff 工具确认行为变化。不要只根据本说明行号定位，因为新增注释和空行会使行号变化。

