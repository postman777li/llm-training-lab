# Day 9 Language Modeling 语言模型在预测什么

## 今天在干什么

用少量文本构造训练 Batch，送入已有 Qwen 模型，检查每个位置预测下一个 Token 的分数。

## 今天的核心

**Next Token Prediction：位置 t 的 logits 描述给定前缀 x≤t 后，下一个 Token 的条件分布。**

## 输入 处理 输出

- 输入：原始字符串列表 TEXTS 与已缓存的模型、Tokenizer。
- 处理：load_tokenizer → build_features → build_batch → validate_batch → inspect_next_token_pairs → load_model → forward_and_inspect。
- 产出：带 EOS 的 features、input_ids/attention_mask/labels 三个 Tensor、logits 与模型自带 Loss。
- 参数是否更新：否，本日不执行训练更新。

对应代码：[language_modeling.py](language_modeling.py)。先读本页总结，再对照代码中的同名函数；模块整体逻辑见 [README.md](README.md)。

## 用一个例子看懂

示意 Token 序列 [11,12,13,99] 中，99 是 EOS。位置 0 的 logits 用于预测 12，位置 1 预测 13，位置 2 预测 99。模型一次输出所有位置的分数，不表示它能偷看未来：Causal Mask 限制每个位置只读取自身及之前的上下文。

文本 → Tokenizer → 每条末尾补 EOS → Data Collator 动态 Padding → [B,T] 输入 → 模型 → [B,T,V] logits。

## 核心概念

- Language Modeling 学习序列概率；链式分解为 P(x₁,…,xₜ)=∏P(xᵢ|x₍<ᵢ₎)。没有 BOS 等起始上下文时，当前实现从序列第二个 Token 开始计算目标。
- Softmax(logits[t]) 得到的就是条件概率。“条件”是模型已经读取的前缀，不需要额外写一个条件概率函数。
- Causal LM 依靠从左向右的可见性预测下一个 Token；Masked LM 通常根据两侧上下文预测被遮盖位置，训练目标与可见性不同。
- labels 有效位置复制 input_ids；它们尚未手动 shift。模型内部在计算 Causal LM Loss 时对齐预测与下一个位置。
- attention_mask 识别 Padding；Causal Mask 防止看到未来；labels=-100 屏蔽损失，三者承担不同职责。

## 与前面代码的关系

复用 Day 8 的 configure_tokenizer 和 build_data_collator，不重新写 Padding 与 labels 逻辑。build_features 给 EOS 留一个位置，检查空文本；validate_batch 检查维度、合法 ID、有效标签和结尾 EOS。load_model 选择 CPU/GPU 并设为 eval；forward_and_inspect 在 no_grad 中检查输出。

今天只做前向传播和诊断，没有 backward、optimizer.step，不更新权重。它不是训练一个新模型。

## 应观察的结果

input_ids、attention_mask、labels 应同为 [B,T]；logits 为 [B,T,V]。Padding 的 labels 为 -100，真实 EOS 仍参与监督。argmax 只是查看最高分候选，不等于 generate 的完整生成过程，也不能期待每个训练目标都被现有模型预测正确。

## 运行

```powershell
python module03_pretraining/language_modeling.py
```

使用已缓存的配套 Tokenizer；Day 9–10 还需要模型权重。

## 课堂概念与语法补充

以下保留聊天中可读取的原理、API 和编写顺序说明；完整可执行代码以同目录 Python 文件为准，避免沿用旧版本课程代码。

# 模块三：预训练与语言模型训练机制

Stage 2 · LLM Training & Fine-tuning

阶段二整体进度  **8 / 30 天**

我已经通过 GitHub 读取了你的仓库，包括根目录 README、模块三的文件结构、模块一的模型加载代码、模块二 Day 8 的完整数据管线以及数据流说明。

接下来遵循你的六条学习准则，尤其是新增的两个要求：

- 代码以真实大模型算法工程的需求为导向，不为了教学而堆砌无用代码。
- 在给出完整代码之前，先站在你的视角讲清楚如何从零开始编写、先写哪个函数、为什么写这个函数，以及数据如何在函数之间流动。

不额外布置作业，不重复前面已经掌握的知识。

你最后一句写的是模块一，结合前文，我按\*\*本窗口仅完成模块三（Day 9–12）\*\*执行。

## 0. 项目结构与前置代码衔接

你的 GitHub 仓库 已经提前建立好了全部七个模块的目录，不需要重新创建项目。

```text
llm-training-lab/
├── module01_huggingface/       # 已完成
├── module02_datasets/          # 已完成
├── module03_pretraining/       # 当前模块
│   ├── language_modeling.py    # Day 9
│   ├── causal_lm_loss.py        # Day 10
│   ├── pretraining_data.py      # Day 11
│   └── continued_pretraining.py # Day 12
├── module04_sft/
├── module05_peft_lora/
├── module06_qlora/
├── module07_projects/
├── requirements.txt
└── README.md
```

模块三的四个 Python 文件目前均有对应的规划位置，其中 Day 9 的文件还是待学习占位文件，今天直接替换其内容即可。

| 天数 | 学习内容 | 工程成果 |
|--------|--------|--------|
| **Day 9** | Language Modeling | 验证语言模型训练样本及预测关系 |
| Day 10 | Causal LM Loss | 手动计算并验证模型 Loss |
| Day 11 | 预训练数据管线 | 构建可用于持续预训练的数据管线 |
| Day 12 | 持续预训练 | 完成真实模型训练实验 |

---

# Day 9：Language Modeling 语言建模

今天最核心的问题是：

**大语言模型究竟在学习什么？我们在模块二构造出来的 Batch，模型拿到之后究竟是怎么使用的？**

先看整个学习路线的数据流。

模块一 · 已完成

**模型与 Tokenizer 加载**

AutoTokenizer / AutoModelForCausalLM

模块二 · 已完成

**原始数据 → 训练 Batch**

清洗 → 去重 → Tokenization → Collator

input_ids

attention_mask

labels

Day 9 · 今天

**理解输入与下一个 Token 的预测关系**

Next Token Prediction / Causal LM / Forward

Day 10

**Logits → Loss**

Day 11–12

**完整预训练数据管线 → 实际训练**

今天不再从头学习 Dataset、DataLoader，也不重新实现 Transformer。

我们要把已经学过的数据处理和模型本身真正连接起来。

## 1. 通过例子理解 Language Modeling

### 1.1 什么是语言建模？

假设我们有一段训练语料：

```text
我喜欢学习人工智能
```

为了方便理解，假设 Tokenizer 将它划分为：

```python
tokens = ["我", "喜欢", "学习", "人工智能", "EOS"]
```

大语言模型的训练任务就是不断预测下一个 Token。

Next Token Prediction（点击不同位置观察预测过程）

已知上下文

预测目标

模型看到的内容

Transformer + LM Head

应该预测出的下一个 Token

[上一个位置] [下一个位置]

这样，一句话实际上能够产生多个训练目标。

| 模型能看到的内容 | 正确预测目标 |
|--------|--------|
| 我 | 喜欢 |
| 我 喜欢 | 学习 |
| 我 喜欢 学习 | 人工智能 |
| 我 喜欢 学习 人工智能 | EOS |

这就是 **Next Token Prediction（下一词元预测）**。

但是注意，实际训练时并不会把这句话拆成四条数据，分别送进模型四次。

而是利用 Transformer 的并行计算能力，**一次 Forward 同时完成多个位置的预测**。

这也是 Transformer 相比传统 RNN 在训练效率方面的重要优势。

---

## 2. 设计动机：为什么采用 Next Token Prediction？

### 2.1 为什么不直接教模型回答问题？

假设我们希望训练一个具备以下能力的大模型：

- 理解自然语言；
- 回答专业问题；
- 编写 Python 代码；
- 进行数学推理；
- 翻译不同语言。

如果每一种能力都需要人工设计训练标签，那么数据准备成本会非常高。

但 Next Token Prediction 有一个非常重要的优势：

**文本本身就包含了训练所需的正确答案。**

例如：

| 原始文本 | 可以学习的规律 |
|--------|--------|
| 中国的首都是北京 | 世界知识 |
| 太阳从东方升起 | 常识知识 |
| def add(a, b): return a + b | 编程语法 |
| 如果 A 大于 B，B 大于 C，那么 A 大于 C | 逻辑关系 |
| I love artificial intelligence. | 英语语法 |

通过大量预测下一个 Token 的训练，模型可以逐渐学习语言规律、知识关联和一定的推理模式。

这属于 **Self-Supervised Learning（自监督学习）**。

监督信号并不是人工逐条标注出来的，而是直接从原始文本中提取出来的。

---

## 3. 专业概念与底层原理

### 3.1 Language Modeling（语言建模）

语言建模的目标是学习一个 Token 序列的概率分布。

假设有一个长度为 \(T\) 的 Token 序列：

\[
X=(x_1,x_2,\ldots,x_T)
\]

我们可以使用概率链式法则，将整个序列的概率分解为：

\[
P(X)=\prod_{t=1}^{T}P(x_t\mid x_{<t})
\]

也就是：

\[
P(X)=P(x_1)P(x_2\mid x_1)
\cdots P(x_T\mid x_{<T})
\]

例如：

```text
我 喜欢 学习 人工智能
```

它的概率可以分解为：

\[
\begin{aligned}
P(X)={}&P(我)\\
&\times P(喜欢\mid 我)\\
&\times P(学习\mid 我,喜欢)\\
&\times P(人工智能\mid 我,喜欢,学习)
\end{aligned}
\]

模型需要学习的就是这些条件概率。

实际训练没有 BOS 等起始上下文时，通常从序列中的第二个 Token 开始计算预测损失。

### 3.2 Causal Language Modeling（因果语言建模）

Causal LM 的核心限制是：

**当前位置只能利用当前位置及之前的 Token，不能看到未来的 Token。**

### Causal Attention Mask

允许关注

禁止关注

例如，当模型处理“学习”时：

```text
我 喜欢 学习 人工智能 EOS
```

它可以看到：

```text
我 喜欢 学习
```

但是不能看到：

```text
人工智能 EOS
```

否则模型在训练时就能够提前看到正确答案，相当于作弊。

GPT、Qwen、Llama 等生成式大模型主要采用这种语言建模方式。

### 3.3 Masked Language Modeling（掩码语言建模）

除了 Causal LM，还有另一种经典的语言建模方式：Masked LM。

例如，BERT 会对部分 Token 进行掩码：

```text
我 喜欢 [MASK] 人工智能
```

模型的任务是根据左右两侧的上下文预测：

```text
学习
```

**Causal LM**

GPT / Qwen / Llama

**Masked LM**

BERT / RoBERTa

| 对比维度 | Causal LM | Masked LM |
|--------|--------|--------|
| 训练目标 | 预测下一个 Token | 恢复被掩盖的 Token |
| 上下文 | 单向 | 双向 |
| 代表模型 | GPT、Qwen | BERT、RoBERTa |
| 常见用途 | 文本生成、对话 | 文本理解、分类、抽取 |
| HF 模型类 | AutoModelForCausalLM | AutoModelForMaskedLM |

我们后续学习的预训练、SFT、LoRA 和 QLoRA 都会围绕 Causal LM 展开。

### 3.4 Autoregressive（自回归）

你在 Day 4 已经使用过：

```python
output_ids = model.generate(**inputs)
```

其背后的机制就是自回归生成。

每次将模型预测出来的 Token 加入上下文，再继续预测下一个 Token。

这里一定要区分训练与推理：

|  | 训练阶段 | 推理阶段 |
|--------|--------|--------|
| 后续 Token | 使用真实语料中的 Token | 使用模型生成的 Token |
| 计算方式 | 多个位置可以并行预测 | 通常逐 Token 生成 |
| 主要目标 | 优化模型参数 | 获得生成结果 |
| 主要接口 | `model(**batch)` | `model.generate()` |

训练时使用真实的历史 Token 作为上下文，这种方式也称为 Teacher Forcing。

---

## 4. 最重要的知识：为什么 Labels 等于 Input IDs？

我刚才查看了你 Day 8 的 llm_data_pipeline.py，你已经写过下面这段代码：

```python
labels = batch["input_ids"].clone()

labels[batch["attention_mask"] == 0] = -100

batch["labels"] = labels
```

你可能会产生一个疑问：

明明模型要预测下一个 Token，为什么这里 Labels 和 Input IDs 一模一样？

假设：

```python
input_ids = [11, 12, 13, 14, 99]

labels = [11, 12, 13, 14, 99]
```

模型岂不是在预测自己？

**不是，因为 Hugging Face 的 Causal LM 在计算 Loss 时会完成内部错位。**

原始模型输入

模型输出（每个位置预测下一个 Token）

错位之后真正对应的预测目标

等价的数学计算逻辑是：

```python
shift_logits = logits[:, :-1, :]

shift_labels = labels[:, 1:]
```

这两个变量就是 Day 10 要重点学习的内容。

今天只需要牢牢记住：

- 使用 Hugging Face Causal LM 自带的 Loss 时，不需要自己提前错位 Labels。
- 手动计算交叉熵 Loss 时，则需要正确对齐 Logits 和 Labels。
- 如果你提前错位 Labels，再交给模型内部错位，就会导致训练目标错误。

这是大模型训练工程中非常值得注意的一个问题。

---

# 5. Day 9 工程实践：Causal LM 训练样本验证

## 5.1 今天究竟要开发什么？

我们今天不是简单写一个列表切片的教学程序，而是实现一个**语言模型训练数据验证脚本**。

在真实的大模型训练项目中，正式启动训练之前，应该检查：

- Tokenizer 是否正确处理文本及 EOS；
- Padding 是否参与了 Loss；
- Labels 与 Input IDs 是否正确对齐；
- 模型能否正确接收 Batch；
- Logits 的 Shape 是否符合预期；
- 模型 Forward 后是否能够正常产生有限的 Loss。

如果这些环节存在错误，直接启动训练可能会浪费大量 GPU 算力。

今天的代码可以作为后面 Day 10–12 的训练前检查基础。

## 5.2 为什么不直接调用模块二的全部代码？

你目前模块二采用的是：

```text
yahma/alpaca-cleaned
```

其原始结构是：

```python
{
    "instruction": "...",
    "input": "...",
    "output": "..."
}
```

这是指令微调数据，不是典型的纯文本预训练语料。

而模块三主要研究预训练机制，因此今天使用纯文本样本。

不过，模块二已经实现了非常有用的通用函数：

```python
configure_tokenizer()
build_data_collator()
```

尤其是 `build_data_collator()`，它构造的 Batch 完全符合普通 Causal LM 的训练需求。

因此我们将直接复用这两个函数，而不是再写一套 Padding、Attention Mask 和 Labels 处理逻辑。

今天继续使用模块一已经下载的：

```python
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
```

这样可以避免重复下载模型。

注意，这个 Instruct 模型已经经过指令对齐，今天使用它是为了验证 Causal LM 的训练接口。Day 12 正式进行持续预训练实验时，更适合考虑对应的 Base 模型。

---

## 6. 新函数、新 API 与语法讲解

在开始写完整代码之前，先掌握今天可能遇到的新内容。

### 6.1 `sys.path.insert()`：跨模块导入

你现在的代码结构是：

```text
llm-training-lab/
├── module02_datasets/
│   └── llm_data_pipeline.py
└── module03_pretraining/
    └── language_modeling.py
```

假设我们在 `language_modeling.py` 中直接写：

```python
from llm_data_pipeline import build_data_collator
```

Python 默认可能找不到模块二中的文件。

而且你的模块二内部使用的是：

```python
from load_datasets import ...
from data_cleaning import ...
```

因此暂时不能仅通过修改 Day 9 的一条 import 语句解决所有跨模块导入问题。

今天采用一个兼容当前仓库结构的办法：

```python
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODULE02_DIR = PROJECT_ROOT / "module02_datasets"

sys.path.insert(0, str(MODULE02_DIR))
```

逐个理解。

`__file__` 表示当前 Python 文件的路径。

假设当前文件是：

```text
E:\llm-training-lab\module03_pretraining\language_modeling.py
```

那么：

```python
Path(__file__).resolve()
```

得到该文件的绝对路径。

```python
Path(__file__).resolve().parents[0]
```

得到：

```text
E:\llm-training-lab\module03_pretraining
```

而：

```python
Path(__file__).resolve().parents[1]
```

得到项目根目录：

```text
E:\llm-training-lab
```

最后：

```python
sys.path.insert(0, str(MODULE02_DIR))
```

将模块二目录添加到 Python 的模块搜索路径中。

之后就可以正常导入模块二的函数。

这种方式是为了兼容你当前的独立脚本式仓库结构。正式大型工程通常更适合使用 Python 包、规范的模块导入和统一公共组件，后续综合实战时再整合，不需要今天就重构前面的所有代码。

### 6.2 `convert_ids_to_tokens()`

之前你学习过：

```python
tokenizer.decode(ids)
```

它可以将多个 Token ID 还原为完整文本。

今天我们需要观察每一个 Token ID 对应的具体 Token。

```python
ids = tokenizer.encode(
    "我喜欢人工智能",
    add_special_tokens=False
)

tokens = tokenizer.convert_ids_to_tokens(ids)

print(tokens)
```

区别在于：

| API | 返回结果 |
|--------|--------|
| `encode()` | Token ID 列表 |
| `decode()` | 完整文本字符串 |
| `convert_ids_to_tokens()` | 单独的 Token 字符串列表 |

部分 Tokenizer 返回的底层 Token 字符串可能包含字节编码符号，不一定是直观可读的中文，这是正常的。

### 6.3 `argmax(dim=-1)`

假设模型的输出是：

```python
import torch

logits = torch.tensor([
    [0.1, 0.2, 0.9],
    [0.7, 0.1, 0.2]
])
```

这里：

```python
logits.shape

# torch.Size([2, 3])
```

表示两个位置，每个位置有三个候选 Token。

执行：

```python
predicted_ids = logits.argmax(dim=-1)

print(predicted_ids)
```

输出：

```python
tensor([2, 0])
```

解释：

- 第一个位置，最大值为 0.9，对应 Token ID 2。
- 第二个位置，最大值为 0.7，对应 Token ID 0。

真实语言模型的 Logits Shape 是：

```python
[batch_size, sequence_length, vocab_size]
```

调用：

```python
logits.argmax(dim=-1)
```

就能够得到：

```python
[batch_size, sequence_length]
```

即每个位置预测分数最高的 Token ID。

这里不需要提前调用 Softmax，因为 Softmax 不会改变元素的大小排序。

### 6.4 `torch.isfinite()`

训练过程中，Loss 有可能出现：

```python
nan
inf
```

因此需要检查数值是否合法。

```python
loss = torch.tensor(2.5)

print(torch.isfinite(loss).item())

# True
```

如果：

```python
loss = torch.tensor(float("nan"))

print(torch.isfinite(loss).item())

# False
```

这个函数在真实训练中的数值稳定性检查非常常见。

### 6.5 `torch.equal()`

用于判断两个 Tensor 的 Shape 和元素值是否相同。

```python
a = torch.tensor([1, 2, 3])

b = torch.tensor([1, 2, 3])

print(torch.equal(a, b))

# True
```

今天用它检查有效位置上的 Labels 是否与 Input IDs 一致。

### 6.6 字典推导式

假设：

```python
batch = {
    "input_ids": torch.tensor([[1, 2, 3]]),
    "labels": torch.tensor([[1, 2, 3]])
}
```

我们需要将字典里面的所有 Tensor 移动到 GPU。

普通写法：

```python
new_batch = {}

for name, tensor in batch.items():

    new_batch[name] = tensor.to(device)
```

简洁写法：

```python
new_batch = {
    name: tensor.to(device)
    for name, tensor in batch.items()
}
```

两种写法完全可以实现相同的操作。

后者在 PyTorch 训练代码中很常见。

### 6.7 `@torch.no_grad()`

之前你已经学过：

```python
with torch.no_grad():

    outputs = model(**batch)
```

今天介绍另一种写法：

```python
@torch.no_grad()
def forward_model(model, batch):

    return model(**batch)
```

这是装饰器写法。

表示整个函数执行期间都不记录梯度。

今天只进行 Forward 验证，不更新模型参数，所以没有必要构建反向传播计算图。

---

# 7. 站在你的视角：我们应该怎样写出今天的代码？

这一部分是你新增的要求。

先不要看完整代码。假设现在打开 VSCode，面对一个空白的 Python 文件，我们从什么地方开始写？

## 第一步：明确最终目的

我们最终需要得到这样的结果：

```python
outputs = model(**batch)

print(outputs.loss)

print(outputs.logits.shape)
```

但是这里面有两个对象还没有构造：

```python
model
batch
```

所以代码设计首先围绕这两个对象展开。

## 第二步：倒推需要哪些函数

最终目标

**forward_and_inspect()**

使用模型接收 Batch，验证预测关系及 Loss。

model

load_model()

batch

build_batch()

**build_features()**

将原始文本转换为 Token ID 样本

**load_tokenizer()**

加载模块一已经下载好的 Tokenizer

再增加两个工程检查函数：

```python
validate_batch()
inspect_next_token_pairs()
```

一个检查数据是否合法，一个查看真正的下一 Token 预测关系。

## 第三步：确定手敲代码的顺序

| 编写顺序 | 函数 | 为什么要写 |
|--------|--------|--------|
| 1 | 导包、基础配置 | 确定缓存、模型和运行参数 |
| 2 | `load_tokenizer()` | 先取得分词器 |
| 3 | `build_features()` | 原始文本转换成 Token IDs |
| 4 | `build_batch()` | 复用 Day 8 的 Collator |
| 5 | `validate_batch()` | 检查 Labels、Padding |
| 6 | `inspect_next_token_pairs()` | 查看预测目标是否正确 |
| 7 | `load_model()` | 加载真实模型 |
| 8 | `forward_and_inspect()` | 实际执行 Forward |
| 9 | `main()` | 将上述函数串联起来 |

### 7.1 数据流动全过程

假设输入两条文本：

```python
TEXTS = [
    "我喜欢人工智能",
    "Transformer是一种神经网络架构"
]
```

以下 Token ID 均为方便理解而设定的示意值，真实结果由 Qwen Tokenizer 决定。

① 原始数据：list\[str\]

```python
[
    "我喜欢人工智能",
    "Transformer是一种神经网络架构"
]
```

build_features()

② Tokenization：list\[dict\]

```python
[
    {"input_ids": [11, 12, 13, 99]},
    {"input_ids": [21, 22, 23, 24, 25, 99]}
]
```

build_batch() · 复用 Day 8

③ 训练 Batch

```python
{
    "input_ids": [
        [11, 12, 13, 99, 0, 0],
        [21, 22, 23, 24, 25, 99]
    ],
    "attention_mask": [
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1]
    ],
    "labels": [
        [11, 12, 13, 99, -100, -100],
        [21, 22, 23, 24, 25, 99]
    ]
}
```

实际代码中这三个字段均为 Tensor。

validate_batch()

检查数据与标签是否正确，不修改 Batch。

inspect_next_token_pairs()

④ 查看有效预测关系

```python
11 -> 12
12 -> 13
13 -> 99
```

forward_and_inspect()

⑤ 模型输出

```python
outputs.logits  # [B, T, V]
outputs.loss    # 标量
```

其中：

- B：Batch Size。
- T：Sequence Length。
- V：模型输出词表维度。

现在再去敲代码，你应该能够知道每个函数存在的目的，以及它们是如何串联起来的。

---
