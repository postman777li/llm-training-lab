模块二只剩下 **Day 8** 了。学完今天，就可以进入模块三：预训练与语言模型训练机制（Day 9–12）。

| 学习进度 | 主题 |
|--------|--------|
| Day 5 | Hugging Face Datasets |
| Day 6 | 数据集预处理 |
| Day 7 | 大模型数据质量 |
| **Day 8** | **大模型数据组织** |

# Day 8：大模型数据组织

Stage 2 · 模块二最后一课  Day 8 / 30

今天非常重要，因为我们终于要把前面三天处理好的数据，转换成能够直接送入大模型训练的 Batch。

| 学习内容 | 优先级 |
|--------|--------|
| Tokenization | P0 |
| Padding、Truncation | P0 |
| Attention Mask | P0 |
| Labels 与 -100 | P0 |
| Dynamic Padding | P0 |
| Data Collator | P0 |
| Sequence Packing | P0 |

其中有些知识你在 PyTorch 阶段和模块一已经学过了，所以今天重点是理解这些组件在真实大模型训练中如何配合，而不是从头重复学习。

## 一、通过例子理解今天要做什么

昨天得到的清洗后数据集包含：

```python
{
    "instruction": "什么是AI？",
    "input": "",
    "output": "人工智能是一种技术。",
    "text": "Instruction: 什么是AI？\nResponse: 人工智能是一种技术。",
    "prompt_key": "...",
    "sample_key": "...",
    "token_length": 20
}
```

但是模型不能直接接收这些字符串。

我们需要经过以下步骤：

**原始文本**

Day 7 清洗后的 text 字段

**Tokenizer**

文本 → Token IDs

**Dataset**

保存不同长度的 Token 序列

**DataLoader + Data Collator**

组建 Batch、动态 Padding、构造 Labels

**模型输入**

input_ids、attention_mask、labels

这就是今天完整的工程目标。

## 二、为什么需要 Dynamic Padding？

假设 Tokenizer 编码后，有四条样本：

```python
sample1 = [11, 12, 13]
sample2 = [21, 22, 23, 24, 25]
sample3 = [31, 32]
sample4 = [41, 42, 43, 44]
```

它们的长度分别是3、5、2、4。

如果直接转换成一个二维 Tensor，由于每行长度不同，就会报错。

因此我们需要 Padding。

### 2.1 Static Padding（静态填充）

假设设定 `max_length=8`，所有样本统一填充到8个 Token。

真实 Token

Padding

---

总 Token 位置

# 32

有效 Token

# 14

填充比例

# 56.3%

大量位置都被 Padding 占据，可能造成显存和计算资源浪费。

### 2.2 Dynamic Padding（动态填充）

假设 `batch_size=2`。

我们不再提前把整个数据集填充到固定长度，而是在组建每个 Batch 时，根据这个 Batch 中最长的样本进行填充。

**Batch 1：最长样本长度为5**

Shape：\[2, 5\]

---

**Batch 2：最长样本长度为4**

Shape：\[2, 4\]

---

总 Token 位置

# 18

有效 Token

# 14

填充比例

# 22.2%

可以看到，有效 Token 数量没有变化，但是 Padding 数量从18个减少到了4个。

这就是 Dynamic Padding 的设计动机。

专业定义：Dynamic Padding 是在构建每一个训练 Batch 时，根据当前 Batch 的最大序列长度进行动态填充的策略。

对于一个大小为 \(B\) 的 Batch，假设每条样本长度为 \(L_i\)，则：

\[
L_{\max}=\max(L_1,L_2,\ldots,L_B)
\]

Padding 总数量为：

\[
N_{\text{pad}}=B L_{\max}-\sum_{i=1}^{B}L_i
\]

因此，我们通常不在 `dataset.map()` 阶段进行 Padding，而是把 Padding 推迟到 Data Collator 阶段。

## 三、Attention Mask 与 Labels

这是今天最容易混淆的两个概念，尤其是后面进行 SFT 微调时，一定要分清楚。

### 3.1 Attention Mask

假设一个 Batch 中有两条样本：

```python
input_ids = [
    [11, 12, 13, 0,  0],
    [21, 22, 23, 24, 25]
]
```

假设这里的 PAD Token ID 为0。

模型如何知道哪些 Token 是真实数据，哪些是填充数据？

答案就是 `attention_mask`。

```python
attention_mask = [
    [1, 1, 1, 0, 0],
    [1, 1, 1, 1, 1]
]
```

- `1`：真实 Token。
- `0`：Padding Token，通常不应作为有效的注意力上下文。

注意，Attention Mask 和之前学过的 Causal Mask 不是一回事。

| Mask | 解决的问题 |
|--------|--------|
| Attention Mask（此处指 Padding Mask） | 避免关注填充位置 |
| Causal Mask | 避免当前位置看到未来的 Token |

GPT 类模型在训练过程中通常需要同时考虑这两种 Mask。

### 3.2 Labels

假设我们要训练 GPT 模型，输入序列为：

```python
input_ids = [11, 12, 13, 14]
```

GPT 的训练目标是预测下一个 Token。

每个有效预测位置学习预测下一个 Token。

你在手写 Mini-GPT 的时候，可能是自己构造错位的训练标签。

但是在 Hugging Face 的 Qwen 等 Causal LM 模型中，我们通常直接传入：

```python
input_ids = [11, 12, 13, 14]

labels = [11, 12, 13, 14]
```

模型在计算 Loss 时会自动处理预测位置与目标位置的错位关系。

**因此，今天构造 Labels 时不需要手动将序列向左移动一位。**

这个底层机制会在 Day 10 专门结合 Logits 和 Cross Entropy 进行讲解。

### 3.3 为什么 Labels 中会出现 -100？

假设 Padding 后：

```python
input_ids = [
    [11, 12, 13, 0,  0],
    [21, 22, 23, 24, 25]
]
```

如果直接复制成 Labels，模型可能会被要求学习预测 Padding Token。

但是 Padding 只是为了让 Tensor 的形状一致，并不是真正需要学习的内容。

因此我们将对应位置的 Labels 设置为 `-100`：

```python
labels = [
    [11, 12, 13, -100, -100],
    [21, 22, 23,   24,   25]
]
```

PyTorch 的 `CrossEntropyLoss` 默认使用：

```python
ignore_index=-100
```

也就是说，对齐后的目标标签为 `-100` 的位置不参与 Loss 计算。

### 三个字段的对应关系

同一条样本的输入、注意力掩码和训练标签

一定要记住这个区别：

| 字段 | 决定什么 |
|--------|--------|
| `input_ids` | 输入模型的 Token |
| `attention_mask` | 哪些位置是有效的注意力上下文 |
| `labels` | 模型学习预测的目标 |
| `labels=-100` | 哪些目标位置不参与 Loss |

在后面的 SFT 中，我们还可能让 User 部分的 `attention_mask=1`，但将 `labels` 设置为 `-100`。

这样模型能够看到用户的问题，但是不需要学习生成用户的问题，只需要学习如何回答。

---

## 四、Data Collator

### 4.1 回顾之前的 PyTorch DataLoader

你之前已经学过 DataLoader。

```python
loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)
```

但是 DataLoader 默认的 Collate 逻辑无法直接将不同长度的 Token 序列堆叠为 Tensor。

因此，需要提供一个自定义的 `collate_fn`。

```python
loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=data_collator
)
```

### 4.2 Data Collator 到底干什么？

假设 DataLoader 从 Dataset 中取出了两条样本：

```python
features = [
    {"input_ids": [11, 12, 13]},
    {"input_ids": [21, 22, 23, 24, 25]}
]
```

注意，此时还是一个由字典组成的列表。

DataLoader 将这个列表传给 Data Collator：

```python
batch = data_collator(features)
```

Data Collator 负责：

- 对 Token 序列进行 Dynamic Padding。
- 构造 Attention Mask。
- 构造 Labels，并将 Padding 对应的标签设置为 -100。
- 将数据转换为 PyTorch Tensor。

最终得到：

```python
{
    "input_ids": tensor([
        [11, 12, 13, 0,  0],
        [21, 22, 23, 24, 25]
    ]),

    "attention_mask": tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1]
    ]),

    "labels": tensor([
        [11, 12, 13, -100, -100],
        [21, 22, 23,   24,   25]
    ])
}
```

三个 Tensor 的 Shape 都是：

```python
torch.Size([2, 5])
```

### 4.3 Hugging Face 提供的 Data Collator

Hugging Face 已经提供了许多现成的 Data Collator。

| Data Collator | 主要用途 |
|--------|--------|
| `DataCollatorWithPadding` | 动态 Padding |
| `DataCollatorForLanguageModeling` | 语言模型训练 |
| `DataCollatorForSeq2Seq` | Encoder-Decoder 训练 |
| 自定义 Data Collator | 特殊训练目标与数据处理需求 |

对于 GPT 类语言模型，可以使用：

```python
from transformers import DataCollatorForLanguageModeling

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)
```

`mlm=False` 表示采用因果语言模型训练方式，而不是 BERT 类模型的 Masked Language Modeling。该 Collator 会进行动态填充并构造相应的训练标签。

不过今天为了让你真正理解内部机制，我们会**手动实现一个 Data Collator**。

这样以后使用 Trainer 或 SFTTrainer 时，你就知道框架到底帮你做了什么。

---

## 五、Sequence Packing

这是今天最后一个全新的重要概念。

### 5.1 为什么 Dynamic Padding 还不够？

假设最大训练序列长度为8，现有三个样本，长度分别为3、2、3。

普通 Padding 的处理方式：

**不使用 Packing**

有效 Token：8  总位置：24

Token 利用率：33.3%

---

**使用 Packing**

有效 Token：8  总位置：8

Token 利用率：100%（理想化示例）

Packing 的核心思想是：**将多个较短样本组织到一个较长的训练序列中，尽可能减少 Padding。**

### 5.2 Packing 如何实现？

假设有三条已经编码的样本：

```python
sample1 = [11, 12]
sample2 = [21, 22]
sample3 = [31, 32]
```

假设 EOS Token ID 为99。

首先在每条样本后添加 EOS：

```python
sample1 = [11, 12, 99]
sample2 = [21, 22, 99]
sample3 = [31, 32, 99]
```

然后将它们拼接起来：

```python
all_ids = [
    11, 12, 99,
    21, 22, 99,
    31, 32, 99
]
```

假设训练序列长度 `BLOCK_SIZE=6`，那么可以切成：

```python
block1 = [11, 12, 99, 21, 22, 99]

block2 = [31, 32, 99]
```

第二个 Block 可以保留，在后续组建 Batch 时进行 Padding。

这种先拼接再分块的方法也是 Hugging Face 官方因果语言模型训练示例中使用的基本数据组织方式。

### 5.3 Packing 与 Dynamic Padding 的区别

| 对比 | Dynamic Padding | Sequence Packing |
|--------|--------|--------|
| 是否拼接不同样本 | 否 | 是 |
| 是否减少 Padding | 是 | 是 |
| 是否改变样本组织方式 | 否 | 是 |
| 实现复杂度 | 较低 | 较高 |

这里还有一个重要问题：**不同样本之间是否可以互相看到？**

如果只是简单地将样本拼接起来，即使添加了 EOS，后面的样本仍然可能通过注意力机制看到前面的样本。

EOS 并不会自动隔离 Attention。

对于要求不同样本完全独立的 Packing，还需要考虑 Block-diagonal Attention Mask、Position IDs 和样本边界处的 Loss 等问题。

今天只实现基础的连续文本拼接与分块，Day 11 会进一步学习预训练数据管线，正式 SFT 时再考虑对话样本边界。

---

## 六、完整代码前的新函数与语法

### 6.1 tokenizer.pad()

之前我们经常这样使用 Tokenizer：

```python
tokenizer(
    texts,
    padding=True
)
```

但是现在我们已经完成了 Tokenization，手上只有 Token IDs，不需要重新编码文本。

因此可以直接调用 `tokenizer.pad()`。

```python
features = [
    {"input_ids": [11, 12, 13]},
    {"input_ids": [21, 22, 23, 24, 25]}
]

batch = tokenizer.pad(
    features,
    padding=True,
    return_tensors="pt"
)
```

它会使用 Tokenizer 对应的 PAD Token ID 进行动态填充。

**`tokenizer()` 是文本编码，`tokenizer.pad()` 是对已经编码好的数据进行填充。**

### 6.2 Tensor.clone()

这个函数在 PyTorch 阶段接触过，这里简单回顾。

```python
import torch

x = torch.tensor([1, 2, 3])

y = x.clone()

y[0] = -100

print(x)
print(y)
```

输出：

```text
tensor([1, 2, 3])
tensor([-100, 2, 3])
```

如果直接写：

```python
y = x
```

那么修改 `y` 也会影响 `x`。

因此，构造 Labels 时需要：

```python
labels = batch["input_ids"].clone()
```

### 6.3 Tensor 布尔索引

```python
import torch

x = torch.tensor([11, 12, 13, 0, 0])

mask = torch.tensor([1, 1, 1, 0, 0])
```

执行：

```python
print(mask == 0)
```

输出：

```python
tensor([False, False, False, True, True])
```

因此可以：

```python
x[mask == 0] = -100
```

输出：

```python
tensor([11, 12, 13, -100, -100])
```

这就是今天构造 Labels 的核心代码：

```python
labels[batch["attention_mask"] == 0] = -100
```

这里根据 `attention_mask` 判断 Padding 位置，而不是直接比较 Token ID，可以避免某些模型将 EOS 和 PAD 设置为相同 ID 时，误屏蔽真实的 EOS 标签。

### 6.4 append() 与 extend()

这两个函数在 Packing 中会使用到。

```python
a = [1, 2]

a.append([3, 4])

print(a)
```

输出：

```python
[1, 2, [3, 4]]
```

而使用：

```python
a = [1, 2]

a.extend([3, 4])

print(a)
```

输出：

```python
[1, 2, 3, 4]
```

Packing 需要将多个 Token 序列连接起来，所以使用 `extend()`。

### 6.5 range() 的第三个参数

```python
for i in range(0, 20, 5):
    print(i)
```

输出：

```text
0
5
10
15
```

因此可以通过：

```python
ids = [1, 2, 3, 4, 5, 6]

for i in range(0, len(ids), 2):
    print(ids[i:i + 2])
```

输出：

```python
[1, 2]
[3, 4]
[5, 6]
```

这就是固定长度分块的实现方式。

### 6.6 嵌套函数作为 Collator

```python
def build_collator(tokenizer):

    def collate_fn(features):

        return tokenizer.pad(
            features,
            padding=True,
            return_tensors="pt"
        )

    return collate_fn
```

注意最后返回的是函数本身。

```python
data_collator = build_collator(tokenizer)
```

此时 `data_collator` 就是内部的 `collate_fn`，并且能够使用外部传入的 `tokenizer`。

这种机制叫作闭包（Closure）。

随后：

```python
loader = DataLoader(
    dataset,
    batch_size=2,
    collate_fn=data_collator
)
```

DataLoader 就会在每次构造 Batch 时调用这个函数。

---

## 七、Day 8 工程实践

### 7.1 项目结构

**llm-training-lab/**

module01_huggingface/

module02_datasets/

load_datasets.py
Day 5

dataset_processing.py
Day 6

data_cleaning.py
Day 7

**llm_data_pipeline.py** 今天实现

今天会大量复用前面编写的代码。

```python
from load_datasets import (
    load_public_dataset,
    SEED
)

from data_cleaning import (
    load_tokenizer,
    clean_dataset,
    split_clean_dataset,
    check_data_leakage
)
```

这样 Day 5–8 就真正串联起来了。

不需要修改前面的文件，也不需要安装新的依赖。

### 7.2 完整代码

**文件位置：`module02_datasets/llm_data_pipeline.py`**

```python

import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"E:\huggingface\datasets"

import torch

from datasets import Dataset
from torch.utils.data import DataLoader

# 复用 Day 5
from load_datasets import (
    load_public_dataset,
    SEED
)

# 复用 Day 7
from data_cleaning import (
    load_tokenizer,
    clean_dataset,
    split_clean_dataset,
    check_data_leakage
)

# ============================================
# 1. 基本配置
# ============================================

MAX_LENGTH = 512

BATCH_SIZE = 4

BLOCK_SIZE = 512

# ============================================
# 2. 配置 Tokenizer
# ============================================

def configure_tokenizer(tokenizer):

    # 如果没有 PAD Token，则使用 EOS Token
    if tokenizer.pad_token is None:

        tokenizer.pad_token = tokenizer.eos_token

    # 训练阶段使用右侧 Padding
    tokenizer.padding_side = "right"

    print("\n========== Tokenizer 配置 ==========")

    print("PAD Token:", tokenizer.pad_token)
    print("PAD Token ID:", tokenizer.pad_token_id)

    print("EOS Token:", tokenizer.eos_token)
    print("EOS Token ID:", tokenizer.eos_token_id)

    return tokenizer

# ============================================
# 3. Tokenization
# ============================================

def tokenize_dataset(dataset_dict, tokenizer):

    print("\n========== Tokenization ==========")

    def tokenize_batch(batch):

        # 预留一个位置给 EOS
        encoded = tokenizer(
            batch["text"],
            add_special_tokens=False,
            padding=False,
            truncation=True,
            max_length=MAX_LENGTH - 1
        )

        input_ids = []

        for ids in encoded["input_ids"]:

            # 在每条样本末尾添加 EOS
            ids = ids + [tokenizer.eos_token_id]

            input_ids.append(ids)

        return {
            "input_ids": input_ids
        }

    tokenized_dataset = dataset_dict.map(
        tokenize_batch,
        batched=True,
        batch_size=100,
        remove_columns=dataset_dict["train"].column_names
    )

    print(tokenized_dataset)

    print("\n第一条编码后的训练样本:")

    print(tokenized_dataset["train"][0])

    return tokenized_dataset

# ============================================
# 4. 手动构造 Data Collator
# ============================================

def build_data_collator(tokenizer):

    def collate_fn(features):

        # 动态 Padding，并转换为 Tensor
        batch = tokenizer.pad(
            features,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        # 复制 input_ids 作为 Labels
        labels = batch["input_ids"].clone()

        # Padding 位置不参与 Loss
        labels[batch["attention_mask"] == 0] = -100

        batch["labels"] = labels

        return batch

    return collate_fn

# ============================================
# 5. 构造 DataLoader
# ============================================

def build_dataloaders(tokenized_dataset, tokenizer):

    data_collator = build_data_collator(tokenizer)

    # 固定训练集 Shuffle 的随机种子
    generator = torch.Generator()

    generator.manual_seed(SEED)

    train_loader = DataLoader(
        tokenized_dataset["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=data_collator,
        generator=generator
    )

    validation_loader = DataLoader(
        tokenized_dataset["validation"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=data_collator
    )

    return train_loader, validation_loader

# ============================================
# 6. 查看 Batch
# ============================================

def inspect_batch(loader):

    print("\n========== Batch 信息 ==========")

    batch = next(iter(loader))

    print("Input IDs:")

    print(batch["input_ids"])

    print("\nAttention Mask:")

    print(batch["attention_mask"])

    print("\nLabels:")

    print(batch["labels"])

    print("\n========== Tensor Shape ==========")

    for name, tensor in batch.items():

        print(name, tensor.shape)

    return batch

# ============================================
# 7. 计算 Token 利用率
# ============================================

def inspect_token_utilization(loader):

    total_positions = 0

    valid_tokens = 0

    for batch in loader:

        attention_mask = batch["attention_mask"]

        # Tensor 中所有元素的数量
        total_positions += attention_mask.numel()

        # Attention Mask 中 1 的数量
        valid_tokens += attention_mask.sum().item()

    padding_tokens = total_positions - valid_tokens

    utilization = valid_tokens / total_positions

    print("\n========== Token 利用率 ==========")

    print("总 Token 位置:", total_positions)

    print("有效 Token 数量:", valid_tokens)

    print("Padding 数量:", padding_tokens)

    print(f"Token 利用率: {utilization:.2%}")

    return utilization

# ============================================
# 8. 基础 Sequence Packing
# ============================================

def pack_dataset(dataset):

    print("\n========== Sequence Packing ==========")

    all_ids = []

    # 将所有 Token 序列拼接起来
    # 每条序列已经包含 EOS
    for ids in dataset["input_ids"]:

        all_ids.extend(ids)

    packed_sequences = []

    # 按照 BLOCK_SIZE 进行切分
    for start in range(0, len(all_ids), BLOCK_SIZE):

        block = all_ids[start:start + BLOCK_SIZE]

        if len(block) > 0:

            packed_sequences.append(block)

    # 构造新的 Dataset
    packed_dataset = Dataset.from_dict({
        "input_ids": packed_sequences
    })

    print("Packing 前样本数量:", len(dataset))

    print("Packing 后序列数量:", len(packed_dataset))

    print("有效 Token 总数量:", len(all_ids))

    return packed_dataset

# ============================================
# 9. 比较 Packing 前后利用率
# ============================================

def compare_packing(tokenized_dataset, tokenizer):

    data_collator = build_data_collator(tokenizer)

    train_dataset = tokenized_dataset["train"]

    # Packing 前
    normal_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=data_collator
    )

    print("\n========== Packing 前 ==========")

    normal_utilization = inspect_token_utilization(
        normal_loader
    )

    # Packing 只在训练集内部进行
    packed_dataset = pack_dataset(train_dataset)

    packed_loader = DataLoader(
        packed_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=data_collator
    )

    print("\n========== Packing 后 ==========")

    packed_utilization = inspect_token_utilization(
        packed_loader
    )

    improvement = packed_utilization - normal_utilization

    print("\n========== Packing 效率对比 ==========")

    print(f"Packing 前: {normal_utilization:.2%}")

    print(f"Packing 后: {packed_utilization:.2%}")

    print(f"提升: {improvement * 100:.2f} 个百分点")

# ============================================
# 10. 主函数
# ============================================

def main():

    # Day 5：加载原始数据集
    dataset = load_public_dataset()

    # 加载模块一的 Tokenizer
    tokenizer = load_tokenizer()

    tokenizer = configure_tokenizer(tokenizer)

    # Day 7：数据清洗
    dataset = clean_dataset(
        dataset,
        tokenizer
    )

    # Day 7：按问题划分数据集
    dataset_dict = split_clean_dataset(dataset)

    # Day 7：检查数据泄漏
    check_data_leakage(dataset_dict)

    # Day 8：Tokenization
    tokenized_dataset = tokenize_dataset(
        dataset_dict,
        tokenizer
    )

    # 构造训练集和验证集 DataLoader
    train_loader, validation_loader = build_dataloaders(
        tokenized_dataset,
        tokenizer
    )

    # 查看训练 Batch
    print("\n========== 训练集 Batch ==========")

    inspect_batch(train_loader)

    # 查看验证 Batch
    print("\n========== 验证集 Batch ==========")

    inspect_batch(validation_loader)

    # 比较 Packing 前后的 Token 利用率
    compare_packing(
        tokenized_dataset,
        tokenizer
    )

if __name__ == "__main__":
    main()
```

### 7.3 补充几个简单 API

完整代码中还用到了几个之前接触过的 PyTorch 方法。

**`numel()`：获取 Tensor 元素总数量。**

```python
x = torch.tensor([
    [1, 1, 0],
    [1, 1, 1]
])

print(x.numel())        # 6
print(x.sum().item())   # 5
```

因此：

```python
utilization = x.sum().item() / x.numel()
```

得到有效 Token 的利用率：

```text
83.33%
```

**`next(iter(loader))`：获取第一个 Batch。**

```python
iterator = iter(loader)

batch = next(iterator)
```

相当于从 DataLoader 中取出一批数据。

**`torch.Generator()`：构造随机数生成器。**

```python
generator = torch.Generator()

generator.manual_seed(42)
```

将它传入 DataLoader，可以控制训练数据随机打乱的过程，方便实验复现。

### 7.4 运行方式

在项目根目录下执行：

```powershell
python module02_datasets/llm_data_pipeline.py
```

今天依然不需要加载完整的模型权重，也不需要 GPU。

运行后应该能够看到类似：

```text
========== Tensor Shape ==========

input_ids      torch.Size([4, 186])
attention_mask torch.Size([4, 186])
labels         torch.Size([4, 186])
```

以及类似下面的 Packing 效率对比。

### Sequence Packing 效率对比

以下数值仅为示例，并非实际运行结果。

Packing 前

**53.8%**

Packing 后

**99.7%**

---

示例中的有效 Token 利用率提升

# 45.9 个百分点

具体 Shape 和利用率取决于实际数据分布。我没有在你的本地环境中运行这份代码，也没有修改远程仓库。

另外，今天的 Packing 是用于理解原理的小规模实现，会将整个训练集的 Token 拼接到内存中，不适合直接处理数百 GB 的预训练语料。

---

## 八、串联今天的核心代码

今天的代码虽然比较长，但最重要的是搞清楚下面四个阶段的数据结构。

**① 清洗后的 Dataset**

```python
{
    "text": "I love AI."
}
```

dataset.map(tokenize_batch)

**② Tokenization 之后**

```python
{
    "input_ids": [11, 12, 13]
}
```

每条样本长度不同，还没有 Padding

DataLoader 选择多条样本

**③ Data Collator 接收到的数据**

```python
[
    {"input_ids": [11, 12, 13]},
    {"input_ids": [21, 22]}
]
```

collate_fn(features)

**④ 最终的训练 Batch**

```python
{
    "input_ids": tensor([
        [11, 12, 13],
        [21, 22,  0]
    ]),
    "attention_mask": tensor([
        [1, 1, 1],
        [1, 1, 0]
    ]),
    "labels": tensor([
        [11, 12,   13],
        [21, 22, -100]
    ])
}
```

假设现在已经加载了一个 Hugging Face 的 Causal LM 模型，那么原则上可以直接：

```python
outputs = model(**batch)

loss = outputs.loss
```

前提是模型和 Batch 位于同一设备上。

你会发现，从 Day 5 开始，我们做的所有工作，最终就是为了构造出这个 `batch`。


## 当前实现的工程边界

上述为聊天接口可读取的 Day 8 讲解。当前代码构造 Batch，没有执行模型训练。按问题划分后分别编码，预留一个 EOS 位置，动态 padding，并将 attention_mask 为 0 的 labels 设为 -100。

labels 保留与 input_ids 相同的位置，通常由 AutoModelForCausalLM 内部执行预测对齐，不能再手动重复移位。PAD 与 EOS 相同的情况下，不应按 Token ID 直接屏蔽所有 EOS；当前按 attention_mask 屏蔽才保留真实 EOS 的监督。

这是全序列因果语言模型标签，不是 assistant-only SFT。Packing 仅在训练集内部比较利用率，没有自动替换实际训练 loader。EOS 分隔不等于注意力隔离；基础拼接允许看到前一条样本。all_ids 将全量 Token 放入内存，不适合直接扩展到超大语料。padding 利用率也不能直接当作训练吞吐量。

完整数据流见 [data_flow.md](data_flow.md)，工程适用范围见 [engineering_notes.md](engineering_notes.md)。

