# Day 11 预训练数据管线 把文本变成可复用训练数据

## 今天在干什么

读取 WikiText 的 train/validation，清洗、编码、跨批次拼接与分块，检查数据后保存到磁盘供 Day 12 直接加载。

## 今天的核心

**预处理与训练解耦；Buffer 保留跨批次余数，分别在各 split 内构造连续 Token 块。**

## 输入 处理 输出

- 输入：Salesforce/wikitext 的 wikitext-2-raw-v1；当前选择 5000 行训练文本与 500 行验证文本。
- 处理：load_corpus → load_tokenizer → clean_corpus → build_pretraining_dataset → validate_dataset → inspect_training_batch → save_processed_dataset。
- 产出：Packed DatasetDict、统计信息、dataset 目录及 metadata.json。
- 参数是否更新：否，本日不执行训练更新。

对应代码：[pretraining_data.py](pretraining_data.py)。先读本页总结，再对照代码中的同名函数；模块整体逻辑见 [README.md](README.md)。

## 数据经过每一步长什么样

```text
原始一行：{"text": "I love AI."}
批量读取：{"text": ["文本A", "文本B"]}
编码结果：{"input_ids": [[11,12], [21,22,23]]}
加 EOS 后拼接（99 为示意 EOS）：[11,12,99,21,22,23,99]
若 block_size=5：输出 {"input_ids": [11,12,99,21,22]}
Buffer 剩余：[23,99]，继续接下一批，而不是每批都丢弃
```

当前 BLOCK_SIZE=512、TOKENIZE_BATCH_SIZE=64。Tokenizer 不截断原始文本，不预先 Padding；Packing 将多个文本的 Token 拼接，Chunking 按长度切块。一条长文本可以跨块，EOS 只表示语义边界，不隔离 Attention，切块后的某个块也不一定以 EOS 结尾。

## 生成器与跨批次 Buffer

Dataset.iter(batch_size=...) 分批返回 dict of lists；yield 每次产出一个训练样本，Dataset.from_generator 将产出构造成 Dataset。gen_kwargs 给生成器传入原数据、Tokenizer 和长度参数。

usable_length=(len(buffer)//block_size)*block_size；先 yield 满块，再 buffer=buffer[usable_length:] 保留不足一块的尾巴。KEEP_REMAINDER=True 时，整个 split 结束后仅保留长度至少 2 的最终尾块；只剩一个 Token 不足以形成一次 next-token 预测。False 则丢弃最终余数。

与 Day 8 将整个训练集一次拼到 all_ids 相比，此实现按批处理并保留余数。但内存仍受当前编码批次及单条长文本影响，并非完整的分布式大数据系统。

## 数据质量与边界检查

clean_corpus 检查字符串类型、空行和 U+FFFD；每个 split 清洗后必须非空。这不是全面内容质量审查，也没有额外近似去重。train 和 validation 分开 Packing，不可先合并再分块后随机拆分，否则可能造成泄漏。

validate_dataset 检查块长度 2–512、合法 ID、短块只在最后；统计样本数、Token 数、预测目标数和短块数。当前连续未掩码序列长度 T 产生 T−1 个目标，所以 total_targets=Σ(T−1)，不是 total_tokens。

inspect_training_batch 复用 Day 8 的 collator，检查有效位置 labels=input_ids，Padding 标签为 -100。数据集持久化只存 input_ids，labels 和 attention_mask 在组成 Batch 时构造，避免将 Padding 永久写死。

## 保存在哪里

```text
E:\\llm_training_data\\wikitext_qwen\\dataset
E:\\llm_training_data\\wikitext_qwen\\metadata.json
```

save_to_disk 保存 DatasetDict；metadata 记录数据 ID、配置、模型 ID、Tokenizer 大小、EOS、样本选择范围、block size、余数策略和统计。之后 load_from_disk 并核对 split 样本数，验证基本保存流程；这不等于逐字节全量内容校验。

Day 11 没有加载模型权重或执行训练；产出可以用于多次不同训练参数实验。metadata 当前未固定 Hub revision、完整分词器指纹及所有依赖版本，跨环境复现还应补充这些记录。

## 运行

```powershell
python module03_pretraining/pretraining_data.py
```

使用已缓存的配套 Tokenizer；Day 9–10 还需要模型权重。

## 课堂概念与语法补充

以下保留聊天中可读取的原理、API 和编写顺序说明；完整可执行代码以同目录 Python 文件为准，避免沿用旧版本课程代码。

# Day 11：预训练数据管线

模块三 · Pretraining Data Pipeline

阶段二学习进度

**10 / 30 天**

今天是正式训练前的最后一个准备阶段。

你在 Day 8 已经实现过基础的 Sequence Packing，在 Day 9、10 又完成了模型 Forward 和 Loss 的验证。因此今天不会简单重复这些代码，而是解决之前尚未解决的真实工程问题：

- 如何处理大量纯文本预训练语料？
- 如何避免一次性将所有 Token 加载到内存？
- 如何处理不同文档、不同处理批次之间的 Token 边界？
- 如何减少训练数据浪费？
- 如何将处理好的数据持久化，供后续训练直接加载？

**今天的最终成果：构建一套可以直接供 Day 12 持续预训练使用的数据管线。**

---

## 一、通过例子理解预训练数据组织

### 1.1 真实的预训练数据长什么样？

模块二使用的是 Alpaca 指令数据：

```python
{
    "instruction": "什么是人工智能？",
    "input": "",
    "output": "人工智能是一种..."
}
```

但典型的预训练语料可能来自书籍、网页、论文、代码等，通常可以统一组织成：

```python
[
    {"text": "人工智能是计算机科学的一个分支..."},
    {"text": "Transformer是一种神经网络架构..."},
    {"text": "深度学习通过多层神经网络..."}
]
```

预训练不要求每条数据都是一个问题和一个答案。

它只需要通过大量文本进行 Next Token Prediction。

### 1.2 为什么不能直接把这些文档送进模型？

假设三个文档经过 Tokenizer 编码，并添加 EOS 后，得到：

```python
doc1 = [11, 12, 13, 99]

doc2 = [21, 22, 23, 24, 25, 99]

doc3 = [31, 32, 99]
```

假设我们统一使用长度为 8 的训练序列。

如果每条文档分别训练，就会产生大量 Padding。

### 普通 Padding 与 Sequence Packing 对比

普通 Padding：每条文档补齐至 8 个位置

有效 Token 利用率

## 54.17%

---

Sequence Packing：先拼接文档，再统一分块

保留并填充最后一个分块时的利用率

## 81.25%

这就是为什么预训练通常会采用连续 Token 流与固定长度分块的方式组织数据。

注意，有效 Token 利用率的提升不等于训练速度一定同比例提升，但它能够减少不必要的 Padding 计算。

---

## 二、设计动机：Day 8 的代码还存在什么问题？

你之前在 `module02_datasets/llm_data_pipeline.py` 中实现的 Packing 核心代码是：

```python
all_ids = []

for ids in dataset["input_ids"]:

    all_ids.extend(ids)

packed_sequences = []

for start in range(0, len(all_ids), BLOCK_SIZE):

    block = all_ids[start:start + BLOCK_SIZE]

    if len(block) > 0:

        packed_sequences.append(block)
```

这份代码在小规模数据集上没有问题。

但是，假设真实预训练数据包含数十亿个 Token。

```python
all_ids = [...]
```

就会变成一个非常巨大的 Python 列表，消耗大量内存。

### 2.1 如何解决？

不再一次性拼接所有数据，而是采用 **Buffer（缓冲区）+ 分批处理 + 逐块输出** 的方式。

假设：

```python
BLOCK_SIZE = 5
```

**Buffer 工作过程**

已读取  / 4 条文档

---

已经输出的完整训练分块

Buffer 中保留的余数

[上一步] [读取下一条文档]

核心思想就是：

**凑够一个 Block 就输出，剩余 Token 留在 Buffer 中，等待下一批数据。**

这样不需要在内存中保存整个语料库的 Token ID。

---

## 三、专业概念与底层原理

### 3.1 Chunking（分块）

将连续的 Token 序列切分成固定长度的训练样本。

假设：

```python
BLOCK_SIZE = 4

input_ids = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
```

分块后：

```python
[
    [11, 12, 13, 14],
    [15, 16, 17, 18]
]
```

剩余：

```python
[19, 20]
```

真实训练中常见的 Block Size 包括 512、1024、2048、4096 等，具体取决于模型上下文长度、训练目标及硬件条件。

今天我们设置为：

```python
BLOCK_SIZE = 512
```

### 3.2 Sequence Packing（序列打包）

Chunking 和 Packing 有什么区别？

| 概念 | 主要作用 |
|--------|--------|
| Chunking | 将长序列切分成多个短序列 |
| Packing | 将多个短序列拼接，提高 Token 利用率 |
| Buffer | 保存暂时不足一个 Block 的 Token |
| Padding | 将不足指定长度的序列补齐 |
| Truncation | 截断超出指定长度的部分 |

今天采用的方式就是：

```text
多个原始文本
    ↓
Tokenizer
    ↓
EOS 分隔
    ↓
Sequence Packing
    ↓
Chunking
    ↓
固定长度训练样本
```

### 3.3 为什么不直接使用 Dataset.map() 分块？

Hugging Face 中一种常见的基础实现是：

```python
dataset.map(
    group_texts,
    batched=True,
    batch_size=100
)
```

但是，如果每次调用 `group_texts()` 都独立完成拼接和分块，就可能出现下面的问题。

假设 Block Size 为 512。

| map 批次 | Token 数量 | 完整 Block | 剩余 Token |
|--------|--------|--------|--------|
| Batch 1 | 1300 | 2 | 276 |
| Batch 2 | 1700 | 3 | 164 |
| Batch 3 | 1800 | 3 | 264 |
| 合计 | 4800 | 8 | 704 |

如果每个 Batch 都丢弃余数，那么总共损失 704 个 Token。

但如果使用跨批次 Buffer：

\[
4800=9\times512+192
\]

最终可以得到 9 个完整 Block，只需要处理最后剩余的 192 个 Token。

这就是今天相较 Day 8 更进一步的地方：**有界缓冲、跨批次保留余数、逐步生成训练样本。**

### 3.4 EOS 是否能够隔离不同文档的 Attention？

这是一个非常重要的工程细节。

假设我们拼接了两篇文档：

```python
input_ids = [
    11, 12, 13, 99,
    21, 22, 23, 99
]
```

其中 99 表示 EOS。

文档 A 内部 Attention

文档 B 内部 Attention

跨文档 Attention

普通 Causal Mask 下，第二篇文档仍然可以关注第一篇文档。

**EOS 只是一个特殊 Token，并不会自动阻断 Attention。**

它能够告诉模型前一段文本已经结束，但如果使用普通 Causal Mask，第二篇文档仍然能够看到第一篇文档。

在预训练中，将文档通过 EOS 拼接成连续 Token 流是一种常见方案。

但是在部分 SFT Packing 场景中，我们希望不同指令样本之间完全独立，这时就可能需要：

- Block Diagonal Attention Mask（块对角注意力掩码）。
- Position IDs Reset（位置编号重置）。
- 专门的变长 Attention 实现。

今天不引入这些复杂机制，后面学习 SFT 时再进一步区分。

---

## 四、今天的真实工程任务

### 4.1 使用什么数据集？

今天使用 Hugging Face 上的公开语言建模数据集：

Salesforce/wikitext

具体配置：

```python
DATASET_ID = "Salesforce/wikitext"

DATASET_CONFIG = "wikitext-2-raw-v1"
```

这是由维基百科文本构成的语言建模数据集，包含 train、validation、test 等划分，适合进行小规模语言建模实验。

数据结构为：

```python
{
    "text": "The history of ..."
}
```

选择这个数据集的原因是它规模较小、结构简单，而且是纯文本语料，不需要处理 Instruction、Input、Output。

需要注意，WikiText 中的一行数据不一定是一篇完整文章。因此，今天会将非空文本行视为文本处理单元，并添加 EOS，而不是声称实现了严格的文章级边界处理。

### 4.2 今天和前面代码如何衔接？

| 已完成代码 | 今天如何使用 |
|--------|--------|
| Day 1–4 模型与 Tokenizer | 继续使用本地 Qwen Tokenizer |
| Day 5–7 数据加载与清洗 | 延续数据处理思路，切换至纯文本数据集 |
| Day 8 Data Collator | 直接复用 |
| Day 8 Sequence Packing | 升级为 Buffer + Generator |
| Day 9 Batch 验证 | 复用 `validate_batch()` |
| Day 10 Loss | Day 12 用于理解和验证训练过程 |

不过，Day 9 的 `validate_batch()` 要求每个样本最后一个有效 Token 必须是 EOS。

今天使用固定长度分块后，一个 Block 可能恰好在文章中间截断，所以这个检查不再适用。

因此今天不直接调用 Day 9 的完整验证函数，而是编写专门针对 Packed Dataset 的验证函数。

这是训练数据规则发生了变化，而不是之前的验证函数写错了。

---

## 五、新函数、新 API 与语法

今天最重要的新知识是 Python Generator。

### 5.1 `yield`：生成器

普通函数：

```python
def get_numbers():

    return [1, 2, 3]
```

调用：

```python
numbers = get_numbers()

print(numbers)
```

直接返回完整列表：

```python
[1, 2, 3]
```

但是生成器函数：

```python
def get_numbers():

    yield 1

    yield 2

    yield 3
```

调用：

```python
numbers = get_numbers()
```

此时并不会直接得到一个列表，而是获得一个 Generator 对象。

执行：

```python
print(next(numbers))  # 1

print(next(numbers))  # 2

print(next(numbers))  # 3
```

每执行一次 `next()`，函数就继续运行到下一次 `yield` 的位置，并保留之前的运行状态。

**普通 return**

一次性返回

**yield**

逐个产生结果

[重置] [next()]

对于大型预训练数据来说，`yield` 可以让我们每生成一个 Block 就交给下游处理，不必把所有 Block 存进列表。

### 5.2 `Dataset.from_generator()`

之前你使用过：

```python
dataset = Dataset.from_dict({
    "input_ids": [
        [1, 2, 3],
        [4, 5, 6]
    ]
})
```

今天换一种方式：

```python
from datasets import Dataset

def generate_samples():

    yield {
        "input_ids": [1, 2, 3]
    }

    yield {
        "input_ids": [4, 5, 6]
    }

dataset = Dataset.from_generator(
    generate_samples
)
```

最终得到的仍然是：

```python
Dataset({
    features: ['input_ids'],
    num_rows: 2
})
```

注意这里：

```python
Dataset.from_generator(generate_samples)
```

传入的是函数本身，没有加括号。

Hugging Face 会调用这个函数，逐步读取它生成的数据，将数据写入磁盘上的 Arrow 缓存，并构建 Dataset。

因此，相比先构造一个包含所有训练样本的大列表，这种方式更加适合大规模数据处理。

### 5.3 `gen_kwargs`

如果生成器需要参数怎么办？

```python
def generate_samples(count):

    for i in range(count):

        yield {"value": i}
```

调用：

```python
dataset = Dataset.from_generator(
    generate_samples,
    gen_kwargs={
        "count": 3
    }
)
```

相当于 Hugging Face 内部调用：

```python
generate_samples(count=3)
```

最终得到：

```python
[
    {"value": 0},
    {"value": 1},
    {"value": 2}
]
```

### 5.4 `Dataset.iter(batch_size=...)`

之前你学过逐条遍历 Dataset：

```python
for sample in dataset:

    print(sample)
```

今天使用分批遍历：

```python
dataset = Dataset.from_dict({
    "text": ["hello", "world", "AI"]
})
```

执行：

```python
for batch in dataset.iter(batch_size=2):

    print(batch)
```

第一次：

```python
{
    "text": ["hello", "world"]
}
```

第二次：

```python
{
    "text": ["AI"]
}
```

这样就能直接将一批文本传入 Tokenizer，提高处理效率。

注意，它与 PyTorch 的 DataLoader 不同。这里主要用于原始数据的分批预处理，还没有生成训练 Tensor。

### 5.5 Buffer 的切片处理

假设：

```python
buffer = [11, 12, 13, 14, 15, 16, 17]

BLOCK_SIZE = 5
```

取出完整 Block：

```python
block = buffer[:BLOCK_SIZE]
```

结果：

```python
[11, 12, 13, 14, 15]
```

保留剩余部分：

```python
buffer = buffer[BLOCK_SIZE:]
```

结果：

```python
[16, 17]
```

下一批数据到达后：

```python
buffer.extend([21, 22, 23])
```

变成：

```python
[16, 17, 21, 22, 23]
```

此时又凑够了一个完整 Block。

实际代码会通过偏移量 `offset` 批量取出多个 Block，最后再统一删除已使用的部分，避免每生成一个 Block 都复制整个剩余列表。

### 5.6 `save_to_disk()` 与 `load_from_disk()`

在实际大模型训练中，数据预处理和模型训练通常可以作为两个独立阶段。

保存处理后的数据：

```python
dataset.save_to_disk(
    "processed_dataset"
)
```

之后可以直接读取：

```python
from datasets import load_from_disk

dataset = load_from_disk(
    "processed_dataset"
)
```

不需要重新下载、清洗、Tokenization 和 Packing。

这两个方法同样适用于 DatasetDict。

### 5.7 `json.dump()`

我们还需要记录本次数据处理配置，保证后续实验可以追溯。

```python
import json

config = {
    "block_size": 512,
    "model_id": "Qwen/Qwen2.5-0.5B-Instruct"
}

with open("metadata.json", "w", encoding="utf-8") as f:

    json.dump(
        config,
        f,
        ensure_ascii=False,
        indent=4
    )
```

最终生成：

```json
{
    "block_size": 512,
    "model_id": "Qwen/Qwen2.5-0.5B-Instruct"
}
```

在真实工程中，除了保存数据本身，还应该保存对应的处理参数。

---

## 六、站在你的视角：怎么从零编写今天的代码？

### 6.1 先明确最终目标

今天最终要生成：

```python
DatasetDict({
    train: Dataset({
        features: ['input_ids'],
        num_rows: ...
    }),
    validation: Dataset({
        features: ['input_ids'],
        num_rows: ...
    })
})
```

保存到 E 盘。

Day 12 只需要：

```python
dataset = load_from_disk(DATASET_PATH)
```

就可以直接开始训练。

### 6.2 倒推需要哪些函数？

**① load_corpus()**

加载原始 WikiText 数据集

**② clean_corpus()**

过滤空文本和无效数据

**③ generate_packed_samples()**

批量编码、添加 EOS、Buffer 拼接、逐块 yield

**④ build_pretraining_dataset()**

将 Generator 转换为 DatasetDict

**⑤ validate_dataset()**

检查分块长度、Token ID 范围与有效训练目标

**⑥ inspect_training_batch()**

复用 Day 8 Collator，确认数据能用于模型训练

**⑦ save_processed_dataset()**

保存处理后的数据和实验配置

### 6.3 手敲代码顺序

| 顺序 | 编写内容 | 输入 | 输出 |
|--------|--------|--------|--------|
| 1 | 导包与配置 | 无 | 模型、数据路径等配置 |
| 2 | `load_corpus()` | 数据集名称 | DatasetDict |
| 3 | `clean_corpus()` | 原始 DatasetDict | 清洗后的 DatasetDict |
| 4 | `generate_packed_samples()` | Dataset、Tokenizer | Generator |
| 5 | `build_pretraining_dataset()` | 清洗后的数据 | Packed DatasetDict |
| 6 | `validate_dataset()` | Packed DatasetDict | 验证结果 |
| 7 | `inspect_training_batch()` | Dataset、Tokenizer | 训练 Batch 信息 |
| 8 | `save_processed_dataset()` | Packed DatasetDict | 本地数据文件 |
| 9 | `main()` | 无 | 执行完整流程 |

今天最重要的是第 4 个函数。

其他函数主要负责数据读取、检查、保存等工程功能。

---

## 七、核心函数的数据流动

在敲完整代码之前，我们先单独理解最重要的 `generate_packed_samples()`。

假设：

```python
BLOCK_SIZE = 5

TOKENIZE_BATCH_SIZE = 2
```

### 第一步：读取第一批文本

```python
batch = {
    "text": [
        "第一段文本",
        "第二段文本"
    ]
}
```

### 第二步：Tokenizer 编码

假设得到：

```python
encoded = {
    "input_ids": [
        [11, 12],
        [21, 22, 23]
    ]
}
```

### 第三步：添加 EOS 并拼接

```python
buffer = [
    11, 12, 99,
    21, 22, 23, 99
]
```

### 第四步：输出一个完整 Block

```python
yield {
    "input_ids": [11, 12, 99, 21, 22]
}
```

剩余：

```python
buffer = [23, 99]
```

### 第五步：读取第二批文本

假设：

```python
encoded = {
    "input_ids": [
        [31, 32],
        [41, 42, 43]
    ]
}
```

添加 EOS 后继续拼接：

```python
buffer = [
    23, 99,
    31, 32, 99,
    41, 42, 43, 99
]
```

再次输出：

```python
yield {
    "input_ids": [23, 99, 31, 32, 99]
}
```

剩余：

```python
buffer = [41, 42, 43, 99]
```

### 第六步：整个数据集处理结束

最后只剩下 4 个 Token。

今天选择保留长度至少为 2 的最后一个 Block：

```python
yield {
    "input_ids": [41, 42, 43, 99]
}
```

最终生成：

```python
[
    {"input_ids": [11, 12, 99, 21, 22]},

    {"input_ids": [23, 99, 31, 32, 99]},

    {"input_ids": [41, 42, 43, 99]}
]
```

最后一个 Block 长度不足 5，但是后续 Day 8 的 Data Collator 会自动处理 Padding 和 Labels。

如果最后只剩一个 Token，就直接丢弃，因为单独一个 Token 无法构成 Next Token Prediction 的有效训练目标。

这样你应该已经能够理解今天最核心的代码逻辑了。

---
