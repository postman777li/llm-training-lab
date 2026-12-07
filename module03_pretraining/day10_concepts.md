# Day 10 Causal LM Loss 模型怎样衡量预测误差

## 今天在干什么

复用 Day 9 的 Batch 与模型输出，手动实现移位交叉熵，并与 Hugging Face 自带 Loss 比较。

## 今天的核心

**正确对齐 logits[t] 与 labels[t+1]，只在有效目标上计算平均负对数概率。**

## 输入 处理 输出

- 输入：logits [B,T,V]、labels [B,T] 和模型自带的标量 Loss。
- 处理：Day 9 构造并验证 Batch → model(**batch) → shift_predictions → compute_causal_lm_loss / compute_token_losses → compare_losses → inspect_token_losses。
- 产出：手算平均 Loss、逐 Token Loss、有效目标统计、HF 一致性检查及 PPL。
- 参数是否更新：否，本日不执行训练更新。

对应代码：[causal_lm_loss.py](causal_lm_loss.py)。先读本页总结，再对照代码中的同名函数；模块整体逻辑见 [README.md](README.md)。

## 最关键的几行

```python
shift_logits = logits[:, :-1, :]  # [B,T-1,V]
shift_labels = labels[:, 1:]      # [B,T-1]
loss = F.cross_entropy(
    shift_logits.float().reshape(-1, shift_logits.shape[-1]),
    shift_labels.reshape(-1),
    ignore_index=-100,
)
```

举例：labels=[11,12,13,99] 时，用前三个位置的 logits 对齐 [12,13,99]。丢掉最后一个 logits，是因为没有对应的下一 Token 标签；丢掉第一个 label，是因为输入前没有上下文来预测它。

## 为什么是交叉熵

正确目标的概率是 p，则单个目标 Loss=-ln(p)。p=0.8 时 Loss≈0.223；p=0.1 时 Loss≈2.303，正确答案的概率越低，惩罚越大。有效目标平均 Loss=−Σln p(yᵢ|前缀)/N。PyTorch cross_entropy 接收原始 logits，内部包含 log-softmax 的数值稳定计算，不要预先再做 Softmax。

reshape 将 [B,T−1,V] 整理为 [B×(T−1),V]，每行是一项分类预测；目标整理为一维。float 转 FP32 降低低精度计算对验证的干扰，但不会把一个实现错误变正确。

## 掩码与平均数

ignore_index=-100 表示这些 labels 不作为目标，并不是词表里的 Token。reduction=none 保留逐位置损失，忽略位置的结果通常为 0；不能直接对包含这些 0 的整个 Tensor mean，否则会把 Padding 算进分母。应使用 shift_labels!=-100 选出有效位置再求平均。

计算前检查维度、序列至少两 Token 且存在有效目标。compare_losses 使用 isfinite 和 allclose 检查有限值及容差；HF Loss 与手算结果必须使用同一个 Batch、同一次模型输出和一致的归约方式。

## PPL 与边界

PPL=exp(平均负对数似然)，仅适合在同样分词方式、数据、掩码和评估协议下比较。它不是回答准确率，更不能仅凭 PPL 降低断言聊天能力变好。

本日是 Loss 诊断，不执行优化器更新。正式训练通常直接使用模型的 outputs.loss，不必重复手动计算；本日手写用于验证标签和训练目标。后续 SFT 修改 labels 掩码，仍需沿用正确 shift 规则，不能提前移动 labels 后又让模型内部移动一次。

## 运行

```powershell
python module03_pretraining/causal_lm_loss.py
```

使用已缓存的配套 Tokenizer；Day 9–10 还需要模型权重。

## 课堂概念与语法补充

以下保留聊天中可读取的原理、API 和编写顺序说明；完整可执行代码以同目录 Python 文件为准，避免沿用旧版本课程代码。

# Day 10：Causal LM Loss

模块三 · 预训练与语言模型训练机制

阶段二学习进度  **9 / 30 天**

今天直接复用 Day 9 的 `language_modeling.py`，不再重复编写模型加载、Tokenizer 和数据处理代码。

今天要彻底弄懂的就是这两行：

```python
outputs = model(**batch)

loss = outputs.loss
```

Hugging Face 究竟在内部做了什么，才得到了这个 Loss？

今天的最终工程成果是：**手动实现 Causal LM Loss，并与 Hugging Face 内部计算的 Loss 进行数值验证。**

---

## 一、通过例子理解 Causal LM Loss

### 1.1 一个 Token 的 Loss 怎么计算？

昨天我们讲过，假设输入模型：

```text
我喜欢
```

经过 Transformer、LM Head、Softmax 后，模型得到以下概率分布（假设词表只有三个 Token）：

假设真实语料中的下一个 Token 是“学习”。

那么模型的 Loss 为：

\[
L=-\ln P(\text{学习}\mid\text{我喜欢})
\]

代入概率：

\[
L=-\ln(0.6)\approx0.511
\]

这就是一个 Token 对应的交叉熵损失。

### 1.2 为什么要取负对数？

你可以拖动下面的滑块，观察正确 Token 的预测概率与 Loss 之间的关系。

正确 Token 的概率

# %

Cross Entropy Loss

> **滑块**
>
> 当前值不可用。
>
> **范围：** 1 至 100
>
> **步长：** 1
>
> **刻度标签：** 1 — 1% · 50 — 50% · 100 — 100%

| 正确 Token 的概率 | Loss |
|--------|--------|
| 0.99 | 0.010 |
| 0.90 | 0.105 |
| 0.60 | 0.511 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |

所以，模型训练的本质是不断调整参数，使正确 Token 的预测概率越来越大，从而使 Loss 越来越小。

---

## 二、设计动机：为什么需要 Labels Shift？

这是今天最重要的部分。

假设我们输入模型的 Token 序列为：

```python
input_ids = [11, 12, 13, 14, 99]
```

对应：

```text
我 喜欢 学习 AI EOS
```

在 Day 8 的 Data Collator 中，你写过：

```python
labels = batch["input_ids"].clone()
```

所以：

```python
input_ids = [11, 12, 13, 14, 99]
labels    = [11, 12, 13, 14, 99]
```

但是位置 0 的 Logits 应该用于预测“喜欢”，而不是“我”。

因此，计算 Loss 之前必须错位。

位置 t 的 Logits 对应位置 t+1 的 Labels。最后一个位置的 Logits 没有后续目标，因此不参与计算。

具体代码：

```python
shift_logits = logits[:, :-1, :]

shift_labels = labels[:, 1:]
```

假设原始 Shape 是：

```python
logits.shape = [2, 5, 100]
labels.shape = [2, 5]
```

错位后：

```python
shift_logits.shape = [2, 4, 100]
shift_labels.shape = [2, 4]
```

其中 100 是假设的词表大小。

注意：**Logits 里面存储的不是 Token ID，而是每个位置对整个词表的预测分数。**

---

## 三、专业概念与底层运行机制

### 3.1 Cross Entropy（交叉熵）

对于某个位置，模型输出的 Logits 为：

\[
z=(z_1,z_2,\ldots,z_V)
\]

首先通过 Softmax 获得概率：

\[
p_i=\frac{e^{z_i}}{\sum_{j=1}^{V}e^{z_j}}
\]

假设真实目标 Token ID 为 \(y\)，那么该位置的 Loss 就是：

\[
L=-\log p_y
\]

结合整个 Batch，Causal LM 的平均 Loss 为：

\[
\boxed{
L=-\frac{1}{N}
\sum_{(b,t)\in\mathcal M}
\log P_\theta(x_{b,t+1}\mid x_{b,1:t})
}
\]

其中：

- \(b\)：Batch 中第几条样本。
- \(t\)：序列中的位置。
- \(\mathcal M\)：所有参与 Loss 计算的预测位置。
- \(N\)：有效预测目标的总数量。

这里与你昨天理解的条件概率完全一致。

### 3.2 PyTorch 的 CrossEntropyLoss

实际编程时，我们不需要手动执行：

```python
probabilities = torch.softmax(logits, dim=-1)

# 再取真实标签对应的概率
# 再计算负对数
```

PyTorch 已经封装好了：

```python
loss = F.cross_entropy(logits, labels)
```

它在数学上等价于：

```text
LogSoftmax + NLLLoss
```

这样做也具有更好的数值稳定性。

**不要提前对 Logits 调用 Softmax，再传给 `F.cross_entropy()`。**

### 3.3 Attention Mask、Causal Mask 和 Loss Mask

这三个概念非常容易混淆，而且是大模型算法岗的常见面试知识点。

假设 Batch 中有两条长度不同的样本：

```python
input_ids = [
    [11, 12, 13, 99,  0],
    [21, 22, 23, 24, 99]
]

attention_mask = [
    [1, 1, 1, 1, 0],
    [1, 1, 1, 1, 1]
]

labels = [
    [11, 12, 13, 99, -100],
    [21, 22, 23, 24,   99]
]
```

### 三种 Mask 的区别

**Causal Mask**

控制当前位置不能看到未来的 Token，防止提前获得预测答案。

---

**Attention Mask**

标记有效输入与 Padding，避免 Padding 被当作正常上下文。

---

**Loss Mask（错位后）**

决定哪些预测目标参与 Loss 计算，-100 表示忽略。

| Mask | 控制什么 | 主要作用阶段 |
|--------|--------|--------|
| Causal Mask | 能否看到未来 Token | Attention |
| Attention Mask | 哪些输入位置有效 | Attention |
| Loss Mask | 哪些预测目标参与损失 | Loss |

尤其要注意：**某个 Token 不参与 Loss，不代表它不能作为上下文被模型看到。**

后续 SFT 的 Assistant-only Loss 就是利用这个特点实现的。

### 3.4 Ignore Index = -100

对前面的 Labels 进行错位：

```python
shift_labels = [
    [12, 13, 99, -100],
    [22, 23, 24,   99]
]
```

总共有 8 个位置，但是只有 7 个有效预测目标。

假设各位置计算出的 Loss 为：

```python
token_losses = [
    [0.5, 0.8, 0.3, 0.0],
    [0.7, 0.4, 0.6, 0.2]
]
```

最终 Loss 为：

\[
L=\frac{0.5+0.8+0.3+0.7+0.4+0.6+0.2}{7}
=0.5
\]

注意分母是 7，不是 8。

PyTorch 中：

```python
F.cross_entropy(
    logits,
    labels,
    ignore_index=-100,
    reduction="mean"
)
```

会自动完成这个过程。

这也是为什么模块二的 Data Collator 必须将 Padding 对应的 Labels 设置为 -100。

---

# 四、工程实践：手动验证 Hugging Face Causal LM Loss

## 4.1 今天要实现什么？

昨天直接使用了：

```python
outputs = model(**batch)

loss = outputs.loss
```

今天我们将采用两种方式计算 Loss，并检查两者是否一致。

**Day 9 构造的训练 Batch**

input_ids / attention_mask / labels

**AutoModelForCausalLM**

outputs = model(\*\*batch)

```svg
<svg viewBox="0 0 320 32" width="100%" xmlns="http://www.w3.org/2000/svg"><path d="M160 0 V12 H80 V30 M160 12 H240 V30" stroke="currentColor" stroke-opacity=".5" stroke-width="1.5" fill="none" /><path d="M76 25 L80 31 L84 25 M236 25 L240 31 L244 25" stroke="currentColor" fill="none" stroke-opacity=".5" /></svg>
```

**方式一：HF 内部计算**

outputs.loss

hf_loss

**方式二：手动计算**

outputs.logits

Shift → Reshape → Cross Entropy

manual_loss

**数值一致性验证**

torch.allclose(hf_loss, manual_loss)

为什么这在真实工程中有用？

因为将来你可能需要自定义：

- SFT 的 Assistant-only Loss；
- 不同 Token 的 Loss 权重；
- 蒸馏训练的 Loss；
- 不同任务的联合 Loss；
- 自定义训练目标与训练器。

要实现这些功能，首先就必须能够正确计算最基础的 Causal LM Loss。

---

# 五、新函数、新 API 与语法

先掌握下面这些内容，再去敲完整代码。

## 5.1 `torch.nn.functional.cross_entropy()`

最简单的例子：

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([
    [0.1, 2.0, 0.3],
    [2.5, 0.2, 0.1]
])

labels = torch.tensor([1, 0])

loss = F.cross_entropy(
    logits,
    labels
)

print(loss)
```

这里的数据结构：

```python
logits.shape  # [2, 3]
labels.shape  # [2]
```

表示有两个预测目标，每个目标有三个候选类别。

实际上，在语言模型里面，每个 Token 就相当于一个分类问题，类别数量就是词表大小。

## 5.2 `reduction` 参数

```python
loss = F.cross_entropy(
    logits,
    labels,
    reduction="none"
)
```

这个参数决定如何汇总 Loss。

假设两个 Token 的 Loss 分别是 0.3 和 0.5：

| reduction | 返回结果 |
|--------|--------|
| `"none"` | `tensor([0.3, 0.5])` |
| `"sum"` | `tensor(0.8)` |
| `"mean"` | `tensor(0.4)` |

正式训练一般使用 `"mean"`，但进行错误分析时，`"none"` 非常有用，因为它可以让我们看到每个 Token 的具体 Loss。

## 5.3 为什么需要 `reshape()`？

你之前学过 reshape，不过这里有一个新的实际应用场景。

假设：

```python
shift_logits.shape = [2, 4, 100]

shift_labels.shape = [2, 4]
```

我们希望将每个 Token 的预测都视为独立的分类任务。

因此：

```python
flat_logits = shift_logits.reshape(-1, 100)

flat_labels = shift_labels.reshape(-1)
```

将 Batch 维度与序列维度合并，每个 Token 仍然保留 100 个候选分数。

最终：

```python
flat_logits.shape  # [8, 100]

flat_labels.shape  # [8]
```

这就是 `F.cross_entropy()` 常用的输入格式：

```text
Logits：[预测目标数量, 类别数量]
Labels：[预测目标数量]
```

另外，今天选择 `reshape()` 而不是 `view()`，因为经过切片的 Tensor 不一定在内存中连续，`reshape()` 可以在必要时创建副本，更方便处理这种情况。

## 5.4 `.float()`

```python
x = torch.tensor(
    [1.0, 2.0],
    dtype=torch.float16
)

x = x.float()

print(x.dtype)

# torch.float32
```

为什么今天需要它？

Day 9 加载的模型可能使用 FP16 或 BF16，但是计算交叉熵时，我们希望使用 FP32 提高数值稳定性，并与常见的 Hugging Face Causal LM Loss 实现保持一致。

```python
logits = logits.float()
```

注意，这只转换当前 Logits 的数据类型，并不会将整个模型的参数转换成 FP32。

## 5.5 `torch.allclose()`

浮点数计算可能存在微小误差。

```python
a = torch.tensor(2.500001)

b = torch.tensor(2.500002)

result = torch.allclose(
    a,
    b,
    rtol=1e-5,
    atol=1e-5
)

print(result)

# True
```

其中：

- `rtol`：相对误差容忍度。
- `atol`：绝对误差容忍度。

判断依据为：

\[
|a-b|\leq atol+rtol\times|b|
\]

在真实算法工程中，当你手动实现某个算法并希望与官方实现进行对比时，这个函数非常常用。

## 5.6 `torch.exp()`：计算 Perplexity

Perplexity（困惑度，简称 PPL）是语言模型常用的评估指标。

\[
PPL=e^{Loss}
\]

例如：

```python
loss = torch.tensor(2.0)

ppl = torch.exp(loss)

print(ppl)

# tensor(7.3891)
```

直观来说，PPL 越低，说明模型对真实语料的预测越确定。

但必须使用相同的评估数据、Tokenizer 和损失统计口径，才适合直接比较。

Day 12 正式进行持续预训练时，我们会使用它评估模型。

---

# 六、站在你的视角：怎么从零写出今天的代码？

## 6.1 首先确定最终目标

假设打开一个空白 Python 文件。

我们最想实现的是：

```python
hf_loss = outputs.loss

manual_loss = compute_causal_lm_loss(
    outputs.logits,
    batch["labels"]
)

compare_losses(hf_loss, manual_loss)
```

那么倒推一下，需要什么？

```text
outputs
    ├── model
    └── batch
```

这些东西 Day 9 全部已经实现了。

所以今天直接导入 Day 9 的函数：

```python
from language_modeling import (
    TEXTS,
    DEVICE,
    load_tokenizer,
    build_features,
    build_batch,
    validate_batch,
    load_model
)
```

我们只需要重点开发 Loss 相关的功能。

## 6.2 手敲代码的顺序

| 顺序 | 函数 | 具体作用 |
|--------|--------|--------|
| 1 | 导包 | 复用 Day 9 的代码 |
| 2 | `shift_predictions()` | 对齐 Logits 和 Labels |
| 3 | `compute_causal_lm_loss()` | 手动计算交叉熵 |
| 4 | `compute_token_losses()` | 获取每个 Token 的 Loss |
| 5 | `compare_losses()` | 验证与 HF 结果是否一致 |
| 6 | `inspect_token_losses()` | 分析哪些 Token 预测得不好 |
| 7 | `run_loss_experiment()` | 执行完整 Forward 和 Loss 验证 |
| 8 | `main()` | 串联所有代码 |

最核心的其实只有第 2、3、4 个函数。

## 6.3 数据流动全过程

为了方便观察，假设词表大小为 100，Batch Size 为 2。

① 复用 Day 9 构造 Batch

```python
batch = {
    "input_ids":      # [2, 5]
    "attention_mask": # [2, 5]
    "labels":         # [2, 5]
}
```

model(\*\*batch)

② 获得模型输出

```python
outputs.logits  # [2, 5, 100]
outputs.loss    # 标量
```

shift_predictions()

③ 错位

```python
shift_logits  # [2, 4, 100]

shift_labels = [
    [12, 13, 99, -100],
    [22, 23, 24,   99]
]
```

reshape()

④ 展平

```python
flat_logits  # [8, 100]

flat_labels = [
    12, 13, 99, -100,
    22, 23, 24, 99
]
```

F.cross_entropy()

⑤ 获得 Loss

```python
manual_loss = tensor(0.5)
```

compare_losses()

**验证手动 Loss 与 HF Loss 是否一致**

整个过程并不复杂。

后面你看到完整代码时，不要被打印信息和验证逻辑干扰，核心就是：

```python
Logits → Shift → Reshape → CrossEntropy
```

---
