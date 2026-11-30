# Day 3 · Tokenizer 与 Tokenizers

(模块一 · 第 3 天) (核心基础)

今天我们专门解决一个问题：

**我们输入的是中文、英文字符串，但大模型接收的是数字。中间究竟发生了什么？**

这就是 Tokenizer 要解决的问题。

今天继续使用之前下载的 `Qwen/Qwen2.5-0.5B-Instruct`，不需要重新下载模型，所有缓存仍然放在 E 盘。

今日代码：

`module01_huggingface/tokenizer_practice.py`

## 一、先通过例子理解 Tokenizer

假设我们有一句话：

```python
text = "I love artificial intelligence"
```

我们人类看到的是一串英文字符。

但是计算机中的神经网络主要处理的是数字张量，不能直接把这句话当作模型的输入。

所以需要经过一个转换过程：

**原始文本**

# I love AI

**Tokenizer 分词**

(I) (love) (AI)

**Token ID 映射**

## 40

## 3021

## 15235

**模型输入**

## Tensor(\[\[40, 3021, 15235\]\])

上面的 Token 和 ID 仅为示意，不是 Qwen 的实际编码结果。

整个过程可以概括为：

\[
\text{Text}\rightarrow\text{Tokens}\rightarrow\text{Token IDs}
\]

这里要先区分两个概念：

- **Token**：分词之后得到的一个文本单元。
- **Token ID**：这个文本单元在词表中对应的数字编号。

例如：

| Token | Token ID |
|--------|--------|
| `I` | 40 |
| ` love` | 3021 |
| ` AI` | 15235 |

模型最终接收的是 Token ID，而不是 Token 字符串。

## 二、为什么需要 Tokenizer？

你可能会想：为什么不直接按照单词分词，然后给每个单词一个 ID？

例如：

```text
I love artificial intelligence
```

直接拆成：

```text
I / love / artificial / intelligence
```

看起来很合理，但会遇到三个问题。

**问题 1：词汇量太大。**

英语有大量单词、专业词汇、人名、地名和新造词。如果每个完整单词都需要一个独立 ID，词表就会变得非常庞大。

**问题 2：生僻词和新词怎么办？**

例如：

```text
OpenAI
ChatGPT
Transformer
Unbelievable
```

如果某个单词不在词表里，模型就无法直接通过完整单词找到对应 ID。

**问题 3：不同语言怎么办？**

中文、英文、日文等语言的文字结构不同，直接按照空格分词也无法统一处理。

因此，我们需要一种更灵活的方法：

**把单词拆成更小的、有意义的文本单元，让模型能够通过有限的词表表示大量文本。**

这就是 Subword Tokenization（子词分词）的核心动机。

---

## 三、三种经典分词算法

今天的规划要求掌握 BPE、WordPiece、Unigram。

先讲它们为什么出现，再看原理。

### 3.1 BPE（Byte Pair Encoding）

(Qwen2 使用的核心分词方案)

先看一个简单例子。

假设训练语料中有这些单词：

```text
low
lower
lowest
newer
```

最开始，我们可以把字符拆开：

```text
l o w
l o w e r
l o w e s t
n e w e r
```

然后统计相邻字符对出现的频率。

例如：

```text
l + o
o + w
w + e
e + r
```

假设 `l + o` 出现次数最多，就把它合并成一个新 Token：

```text
lo
```

接着继续统计、合并：

```text
lo + w → low
```

再不断重复这个过程，逐渐形成更大的子词单元。

**BPE 合并过程示意**

初始字符

`l` \+ `o` \+ `w` \+ `e` \+ `r`

第一次合并

`lo` \+ `w` \+ `e` \+ `r`

第二次合并

`low` \+ `e` \+ `r`

进一步合并

`lower`

BPE 的核心规则：

1. 从较小的初始单元开始。
2. 统计相邻 Token 对的出现频率。
3. 选择频率最高的相邻对进行合并。
4. 重复合并，直到达到目标词表规模或停止条件。

注意：上面是便于理解的简化示例，真实 BPE 还涉及预分词、字节处理、词表构建等步骤。

**为什么 BPE 有用？**

因为常见单词可以合并成完整 Token，生僻单词则可以拆成多个子词。

例如：

```text
playing → play + ing
```

这样就不必给所有可能的英文单词都分配独立 ID。

### 3.2 WordPiece

WordPiece 和 BPE 看起来很相似：

都是将文本拆成子词，利用有限词表表示大量单词。

但是它们选择子词的策略不同。

- BPE：典型实现按照相邻 Token 对的频率进行合并。
- WordPiece：典型训练方法根据语言模型似然提升等准则选择子词。

例如，WordPiece 常见的表示方式：

```text
playing → play + ##ing
```

这里的 `##` 表示这个 Token 是一个单词内部的后续部分，不能直接理解为独立单词开头。

WordPiece 的典型应用是 BERT。

### 3.3 Unigram

Unigram 的思路又不一样。

你可以把它理解为：

**先准备一个比较大的候选词表，再逐渐删除不重要的 Token。**

例如最初词表可能包含：

```text
a
b
c
ab
bc
abc
```

算法会评估删除某个 Token 后，对整个语料的概率影响。

如果删除某个 Token 对整体概率影响很小，就可以考虑删掉它。

最终得到一个规模更小的词表。

与 BPE 的主要区别：

- BPE：从小的单元开始，不断合并。
- Unigram：从大的候选词表开始，不断裁剪。

### 3.4 三种算法对比

| 算法 | 核心思想 | 典型应用 |
|--------|--------|--------|
| BPE | 频繁相邻单元合并 | GPT、Qwen2 |
| WordPiece | 基于似然等准则选择子词 | BERT |
| Unigram | 从候选词表中逐步删除 | SentencePiece、部分 T5 系列 |

注意，这三种是经典算法，实际模型还会搭配不同的预处理、字节编码和分词器实现，不能只凭算法名称判断整个 Tokenizer 的行为。

### 3.5 Qwen 实际使用哪一种？

这里我们回到自己的模型。

Qwen2.5 使用的是 **Byte-level BPE（字节级 BPE）**。

它和刚才的字符级示意有一个区别：

普通 BPE 可以从字符开始构建词表，而 Byte-level BPE 以 256 种字节值作为基础单元，再通过合并形成子词。

这样可以更好地覆盖不同语言和特殊字符，避免因为某个字符不在基础词表中而无法编码。

Hugging Face 官方文档也明确将 Qwen2 列为 BPE 模型。

---

## 四、Tokenizer 的完整工作流程

刚才我们只关注了分词算法，其实一个完整的 Tokenizer 不仅仅负责切分文本。

它通常包含五个部分：

**1. Normalizer（文本规范化）**

统一文本表示，例如大小写、Unicode 规范化

**2. Pre-tokenizer（预分词）**

先按照空格、标点等规则切分文本片段

**3. Model（分词算法）**

BPE / WordPiece / Unigram，生成 Token

**4. Post-processor（后处理）**

按照模型规则添加需要的特殊 Token

**5. Decoder（解码器）**

将 Token 序列还原为文本

这里特别注意：

- Model 是分词算法本身。
- Decoder 是把 Token 序列还原为文本的组件。
- 它们不是同一个东西。

Hugging Face 的 Tokenizers 库就是按照这种组件化方式组织 Tokenizer 的。

## 五、Fast Tokenizer 与 Slow Tokenizer

你在 Day 2 使用：

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
```

得到的可能是：

```python
Qwen2TokenizerFast
```

为什么有个 Fast？

因为 Hugging Face 有两种主要实现：

| 类型 | 实现方式 | 特点 |
|--------|--------|--------|
| Slow Tokenizer | 主要使用 Python 实现 | 传统实现 |
| Fast Tokenizer | 基于 Rust 的 Tokenizers 库 | 通常速度更快，支持高效批量处理及字符位置映射 |

Fast Tokenizer 的底层由 Rust 实现，但你仍然通过 Python 调用。

例如：

```python
print(tokenizer.is_fast)
```

如果输出：

```text
True
```

说明当前加载的是 Fast Tokenizer。

**Tokenizers 是底层分词库，Transformers 则提供了 AutoTokenizer 等统一接口。**

我们后续实际开发优先使用 Fast Tokenizer。

---

## 六、词表 Vocabulary

理解 Tokenizer 后，还需要理解 Vocabulary（词表）。

前面说过：

```text
Token → Token ID
```

这个映射关系就由词表管理。

例如，假设有这样一个词表：

```python
vocab = {
    "I": 0,
    "love": 1,
    "AI": 2,
    "Python": 3
}
```

那么：

```python
token = "AI"

token_id = vocab[token]

print(token_id)
```

输出：

```text
2
```

实际模型的词表规模要大得多。

例如 Qwen2.5-0.5B：

```python
print(tokenizer.vocab_size)
```

具体大小以 `tokenizer.vocab_size` 的实际输出为准；模型配置中的 `config.vocab_size` 是模型词表维度，可能包含预留位置，不能直接当成分词器基础词表大小。

注意两个容易混淆的概念：

- `tokenizer.vocab_size`：基础词表大小。
- `len(tokenizer)`：完整词表大小，可能还包含后来增加的 Token。

这两个数值不一定相同。

## 七、Special Tokens（特殊 Token）

普通 Token 用来表示文本内容。

但模型还需要一些特殊标记，告诉模型文本的边界、任务结构和对话角色等。

例如：

| 特殊 Token | 常见作用 |
|--------|--------|
| BOS | 序列开始 |
| EOS | 序列结束 |
| PAD | 填充 |
| UNK | 未知 Token |
| SEP | 分隔不同文本段 |
| MASK | 掩盖某个 Token |

注意：不同模型使用的特殊 Token 不完全一样，有些模型甚至不使用独立的 BOS、PAD 或 UNK。

### Qwen 的对话特殊 Token

Qwen Instruct 模型还会使用一些对话结构标记，例如：

```text
<|im_start|>
\n
<|im_end|>
```

可以先这样理解：

```text
<|im_start|>user\n你好<|im_end|>
```

表示一条用户消息。

这些不是普通的文字，而是有专门 ID 的特殊 Token。

今天先知道它们的存在，如何使用它们组织完整对话，我们放到 Day 4 的 Chat Template 中讲。

---

## 八、Tokenizer 的核心 API

接下来学习真正开发中经常使用的几个方法。

### 8.1 tokenize()

将文本切分成 Token 字符串。

```python
text = "I love artificial intelligence"

tokens = tokenizer.tokenize(text)

print(tokens)
```

输出是一个字符串列表，例如：

```python
["I", " love", " artificial", " intelligence"]
```

实际结果取决于模型词表。

### 8.2 convert_tokens_to_ids()

将 Token 字符串转换成 Token ID。

```python
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print(token_ids)
```

例如：

```python
[40, 3021, 12345, 67890]
```

数字仅为示意。

### 8.3 convert_ids_to_tokens()

反过来，将 Token ID 转换成 Token 字符串。

```python
tokens = tokenizer.convert_ids_to_tokens(token_ids)

print(tokens)
```

### 8.4 encode()

直接完成分词和 ID 转换。

```python
input_ids = tokenizer.encode(
    "I love artificial intelligence"
)

print(input_ids)
```

它相当于把前面两个步骤封装起来。

### 8.5 decode()

将 Token ID 转换回文本。

```python
text = tokenizer.decode(input_ids)

print(text)
```

例如：

```text
I love artificial intelligence
```

### 8.6 tokenizer()：最常用的接口

实际上，日常开发中最常用的是直接调用 Tokenizer 对象：

```python
inputs = tokenizer(
    "I love artificial intelligence",
    return_tensors="pt"
)
```

它会返回一个类似字典的 `BatchEncoding` 对象，里面通常包含：

```python
{
    "input_ids": ...,
    "attention_mask": ...
}
```

这就是我们 Day 2 中使用的代码。

### 8.7 Padding 和 Truncation

这两个概念在后续训练中非常重要。

假设我们有两句话：

```python
texts = [
    "I love AI",
    "I love artificial intelligence and deep learning"
]
```

分词后长度可能不同：

```text
第一句：[101, 102, 103]

第二句：[201, 202, 203, 204, 205, 206, 207]
```

但是神经网络通常需要将一批数据组织成统一的张量 Shape。

因此需要 Padding（填充）：

```text
第一句：[101, 102, 103, PAD, PAD, PAD, PAD]

第二句：[201, 202, 203, 204, 205, 206, 207]
```

Truncation（截断）则相反：

如果文本太长，超过规定长度，就截掉超出部分。

常见参数：

```python
inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=32,
    return_tensors="pt"
)
```

| 参数 | 作用 |
|--------|--------|
| `padding=True` | 将同一批次补齐到相同长度 |
| `truncation=True` | 超长文本截断 |
| `max_length=32` | 限制最大 Token 长度 |
| `return_tensors="pt"` | 返回 PyTorch Tensor |

还有一个非常重要的东西：`attention_mask`。

```text
input_ids:
[101, 102, 103, PAD, PAD]

attention_mask:
[  1,   1,   1,   0,   0]
```

- `1`：真实 Token。
- `0`：Padding 位置。

这样模型就能区分真实文本和填充位置。

注意，Padding 是为批量处理服务的，并不意味着模型必须在每个输入后面补齐。

---

## 九、完整工程代码

今天新增文件：

```text
llm-training-lab/
└── module01_huggingface/
    ├── hf_hub_basics.py
    ├── load_model.py
    └── tokenizer_practice.py       # Day 3
```

今天不需要加载 0.5B 的模型权重，只需要加载 Tokenizer，所以运行速度会比较快。

### tokenizer_practice.py

```python

import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"

from transformers import AutoTokenizer

# ============================================
# 1. 基本配置
# ============================================

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

TEXT = "I love artificial intelligence"

# ============================================
# 2. 加载 Tokenizer
# ============================================

def load_tokenizer():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    print("\n========== Tokenizer 信息 ==========")

    print("Tokenizer 类:", type(tokenizer).__name__)
    print("是否为 Fast Tokenizer:", tokenizer.is_fast)
    print("基础词表大小:", tokenizer.vocab_size)
    print("完整词表大小:", len(tokenizer))
    print("Padding 方向:", tokenizer.padding_side)

    # 查看底层分词算法
    if tokenizer.is_fast:
        print("底层分词算法:", tokenizer.backend_tokenizer.model)

    return tokenizer

# ============================================
# 3. 查看 Tokenizer 的分词过程
# ============================================

def inspect_tokens(tokenizer):

    print("\n========== Tokenization ==========")

    # 文本切分为 Token
    tokens = tokenizer.tokenize(TEXT)

    print("原始文本:", TEXT)
    print("Tokens:", tokens)

    # Token 转换为 Token ID
    token_ids = tokenizer.convert_tokens_to_ids(tokens)

    print("Token IDs:", token_ids)

    # 直接使用 encode 完成编码
    encoded_ids = tokenizer.encode(
        TEXT,
        add_special_tokens=False
    )

    print("Encode IDs:", encoded_ids)

    # Token ID 转换回 Token
    decoded_tokens = tokenizer.convert_ids_to_tokens(
        encoded_ids
    )

    print("还原 Tokens:", decoded_tokens)

    # Token ID 解码为文本
    decoded_text = tokenizer.decode(
        encoded_ids,
        skip_special_tokens=False
    )

    print("还原文本:", decoded_text)

    return encoded_ids

# ============================================
# 4. 查看特殊 Token
# ============================================

def inspect_special_tokens(tokenizer):

    print("\n========== Special Tokens ==========")

    print("特殊 Token 映射:")
    print(tokenizer.special_tokens_map)

    print("\n所有特殊 Token:")

    for token in tokenizer.all_special_tokens:

        token_id = tokenizer.convert_tokens_to_ids(token)

        print(
            f"Token: {token:<20} "
            f"ID: {token_id}"
        )

    print("\nBOS Token:", tokenizer.bos_token)
    print("EOS Token:", tokenizer.eos_token)
    print("PAD Token:", tokenizer.pad_token)
    print("UNK Token:", tokenizer.unk_token)

# ============================================
# 5. 批量编码、Padding 与 Truncation
# ============================================

def inspect_batch(tokenizer):

    print("\n========== Batch Encoding ==========")

    texts = [
        "我喜欢人工智能",
        "I am learning large language models"
    ]

    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=32,
        return_tensors="pt"
    )

    print("Input IDs:")
    print(inputs["input_ids"])

    print("\nAttention Mask:")
    print(inputs["attention_mask"])

    print("\nInput Shape:")
    print(inputs["input_ids"].shape)

    print("\nAttention Mask Shape:")
    print(inputs["attention_mask"].shape)

    # 分别解码 Batch 中的文本
    print("\n========== Batch Decode ==========")

    for ids in inputs["input_ids"]:

        decoded_text = tokenizer.decode(
            ids,
            skip_special_tokens=True
        )

        print(decoded_text)

# ============================================
# 6. 主函数
# ============================================

def main():

    tokenizer = load_tokenizer()

    inspect_tokens(tokenizer)

    inspect_special_tokens(tokenizer)

    inspect_batch(tokenizer)

if __name__ == "__main__":
    main()
```

## 十、运行代码与结果分析

运行：

```bash
python module01_huggingface/tokenizer_practice.py
```

重点观察以下几个结果。

### 1. Tokenizer 信息

```text
========== Tokenizer 信息 ==========

Tokenizer 类: Qwen2TokenizerFast
是否为 Fast Tokenizer: True
基础词表大小: 151936
完整词表大小: ...
Padding 方向: ...
底层分词算法: BPE(...)
```

这里最值得关注的是：

```text
底层分词算法: BPE
```

这就验证了我们刚才讲的 Qwen2 使用 BPE。

### 2. Tokenization

```text
========== Tokenization ==========

原始文本: I love artificial intelligence

Tokens: [...]
Token IDs: [...]
Encode IDs: [...]
还原 Tokens: [...]
还原文本: I love artificial intelligence
```

这里你要观察：

- `tokenize()` 得到了 Token 字符串。
- `convert_tokens_to_ids()` 将 Token 转换成 ID。
- `encode()` 将两个步骤封装起来。
- `decode()` 又将 ID 还原成文本。

特别注意：`tokenize()` 的结果可能包含空格信息，例如某个 Token 前面带有空格。这是正常现象，不能随意删除。

### 3. Special Tokens

代码会输出当前 Qwen Tokenizer 实际配置的特殊 Token 及其 ID。

不要死记某个 Token 的 ID，因为不同模型的词表映射不同。

### 4. Batch Encoding

重点观察：

```text
Input Shape:
torch.Size([2, ...])

Attention Mask Shape:
torch.Size([2, ...])
```

第一维的 `2` 就是 Batch Size，第二维是填充之后的统一序列长度。

这和你之前学过的 PyTorch Batch、Tensor Shape 是直接衔接的。

---

## 十一、Day 3 知识总结

今天的知识可以分成四个层次：

| 层次 | 必须掌握的知识 |
|--------|--------|
| 分词原理 | BPE、WordPiece、Unigram |
| 分词器结构 | Normalizer、Pre-tokenizer、Model、Post-processor、Decoder |
| Token 映射 | Vocabulary、Token、Token ID、Special Tokens |
| 工程 API | tokenize、encode、decode、Padding、Truncation |

最重要的代码：

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

inputs = tokenizer(
    text,
    return_tensors="pt"
)

input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]
```

以后不论是预训练、SFT 还是 LoRA 微调，这些代码都会反复出现。

## 十二、官方参考资料

- Hugging Face：Tokenization Algorithms：BPE、WordPiece、Unigram 原理。
- Hugging Face Tokenizers：Components：Tokenizer 内部组件。
- Transformers：Tokenizer API：编码、解码、Padding 等 API。
- Qwen2 Tokenizer 官方文档：Qwen2 的 BPE 实现。

---

## Day 3 完成后的知识衔接

(Day 1) **模型下载**

知道模型文件在哪里、分别有什么用。

---

(Day 2) **模型加载**

知道如何将配置和权重恢复成 PyTorch 模型。

---

(Day 3) **Tokenizer**

知道如何把文本转换成模型能够处理的数字。

---

(Day 4) **大模型推理与生成**

把 Tokenizer 和模型真正连接起来，让 Qwen 根据输入生成回答。

Day 4 我们就把前三天的知识串起来，完成一次真正的开源大模型文本生成，并学习 `generate()`、Temperature、Top-k、Top-p、EOS 和 Chat Template。

**今天先把 `tokenizer_practice.py` 完整敲一遍、运行成功。** 不用额外做题或写其他代码。

## 课后追问 tokenizer 为什么能直接调用

这里涉及 Python 中一个特殊的方法：**`__call__()`**。

## 1. 为什么 tokenizer 可以直接传入参数？

先看一个最简单的例子：

```python
class Calculator:

    def __call__(self, a, b):
        return a + b

calc = Calculator()

print(calc(3, 5))  # 输出 8
```

`calc` 明明是一个对象，为什么可以像函数一样调用？

因为它的类内部实现了 `__call__()` 方法。

```python
calc(3, 5)

# 等价于
calc.__call__(3, 5)
```

而 `tokenizer` 对象也实现了这个方法。

所以：

```python
inputs = tokenizer(texts, padding=True)
```

本质上就是调用：

```python
inputs = tokenizer.__call__(texts, padding=True)
```

## 2. 为什么不需要调用 tokenize 和 encode？

因为 `__call__()` 是一个封装程度更高的接口，内部帮你完成了这些操作。

| 方法 | 功能 |
|--------|--------|
| `tokenizer.tokenize()` | 文本 → Token |
| `tokenizer.encode()` | 文本 → Token ID |
| `tokenizer()` | 分词、编码、填充、截断、生成 Mask、转换张量等 |

因此，在实际工程中，我们最常用的是 `tokenizer()`。

## 3. inputs 到底长什么样？

假设两句话编码后的长度分别为 3 和 5，并采用右侧填充，那么 `inputs` 大致如下（数字仅为示意）：

```python
{
    "input_ids": tensor([
        [101, 102, 103,   0,   0],
        [201, 202, 203, 204, 205]
    ]),

    "attention_mask": tensor([
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1]
    ])
}
```

它实际上是一个 `BatchEncoding` 对象，可以像字典一样访问：

```python
inputs["input_ids"]       # 编码后的 Token ID
inputs["attention_mask"]  # 注意力掩码

inputs["input_ids"].shape  # torch.Size([2, 5])
```

甚至可以直接传给模型：

```python
outputs = model(**inputs)
```

**总之，`tokenizer()` 就是一个高度封装的文本编码接口，帮你一次性完成模型输入所需的数据处理，不需要再手动调用 tokenize 和 encode。**
