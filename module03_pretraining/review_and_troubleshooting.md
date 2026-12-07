# 模块三整体复盘与运行追问

日总结与当前实现说明优先见 [模块首页](README.md)。以下保留课堂问答，版本相关结论应以当前安装 API 为准；文中的保存行为是代码的执行逻辑，不表示本次同步已经重新跑完训练。

# 模块三总结：预训练与语言模型训练机制

其实这四天的内容都是围绕一个目标展开的：

**如何将原始文本转换成训练数据，送入大模型，计算 Loss，最终更新模型参数。**

不要把这四天当作四份独立的代码，而应该把它们理解成一套完整的训练系统。

## 一、每天到底学了什么？

| 天数 | 核心内容 | 解决的问题 |
|--------|--------|--------|
| Day 9 | Language Modeling | 模型究竟在预测什么？ |
| Day 10 | Causal LM Loss | 模型如何知道自己预测得好不好？ |
| Day 11 | Pretraining Data | 如何将大量文本组织成训练样本？ |
| Day 12 | Continued Pretraining | 如何真正训练模型并更新参数？ |

Day 11 · 准备数据

**原始文本 → Tokenization → Packing → Dataset**

Day 9 · 模型预测

**Batch → Model Forward → Logits**

Day 10 · 计算损失

**Shift → Reshape → Cross Entropy → Loss**

Day 12 · 参数更新

**Backward → Optimizer → Scheduler**

**训练完成的模型**

Evaluation → Checkpoint → Save Model

注意，学习顺序是 Day 9 → 10 → 11 → 12，但从实际工程的数据流角度来看，应该先处理 Day 11 的数据。

---

## 二、Day 9：模型预测什么？

文件：`language_modeling.py`

假设有一段文本：

```python
text = "我喜欢学习AI"
```

经过 Tokenizer 编码并添加 EOS（以下 ID 为示意）：

```python
input_ids = [11, 12, 13, 14, 99]
```

送入模型：

```python
outputs = model(**batch)

logits = outputs.logits
```

Input IDs：\[1, 5\]

**Transformer + LM Head**

Logits：\[1, 5, vocab_size\]

每个位置输出整个词表的预测分数，用于预测下一个 Token。

### 核心函数

| 函数 | 作用 |
|--------|--------|
| `load_tokenizer()` | 加载分词器 |
| `build_features()` | 文本转换成 Token IDs |
| `build_batch()` | 构造模型需要的三个 Tensor |
| `validate_batch()` | 检查训练数据是否合法 |
| `load_model()` | 加载预训练模型 |
| `forward_and_inspect()` | 执行 Forward，检查预测结果 |

**Day 9 的核心：理解模型的输入和输出，以及 Next Token Prediction 的机制。**

没有进行参数更新。

---

## 三、Day 10：Loss 是怎么计算的？

文件：`causal_lm_loss.py`

Day 9 得到了 Logits，现在我们要判断模型预测得好不好。

核心代码其实只有下面几行：

```python
shift_logits = logits[:, :-1, :]

shift_labels = labels[:, 1:]

loss = F.cross_entropy(
    shift_logits.float().reshape(-1, vocab_size),
    shift_labels.reshape(-1),
    ignore_index=-100
)
```

### 为什么要 Shift？

原始 Input IDs

原始 Labels

Shift

shift_logits：删除最后一个预测位置

shift_labels：删除第一个目标位置

**Cross Entropy Loss**

### 为什么要 Reshape？

因为交叉熵需要知道每个预测位置对应哪个正确类别。

```text
原始 Logits：[B, T, V]
原始 Labels：[B, T]

        ↓ Shift

Logits：[B, T-1, V]
Labels：[B, T-1]

        ↓ Reshape

Logits：[B × (T-1), V]
Labels：[B × (T-1)]

        ↓ Cross Entropy

Loss：标量
```

### 核心函数

| 函数 | 作用 |
|--------|--------|
| `shift_predictions()` | 让预测和正确答案对齐 |
| `compute_causal_lm_loss()` | 计算平均 Loss |
| `compute_token_losses()` | 计算每个 Token 的 Loss |
| `compare_losses()` | 验证手动计算与 HF 内置 Loss 一致 |

**Day 10 的核心：理解 `outputs.loss` 到底是怎么得到的。**

之后正式训练时，直接使用 Hugging Face 内置 Loss 即可，不需要每次手动计算。

---

## 四、Day 11：大量训练数据怎么组织？

文件：`pretraining_data.py`

这一天不涉及模型 Forward，完全是数据处理。

例如，原始数据：

```python
[
    {"text": "第一段文章"},
    {"text": "第二段文章"},
    {"text": "第三段文章"}
]
```

经过 Tokenization：

```python
[
    [11, 12, 13, 99],
    [21, 22, 23, 99],
    [31, 32, 33, 99]
]
```

然后通过 Buffer、Packing 和 Chunking 生成训练样本。

① 原始 Token 序列

buffer.extend()

② 拼接成连续 Token 流

Chunking（假设 Block Size = 5）

③ 通过 yield 逐个输出 Block

Dataset.from_generator()

**Packed Dataset**

save_to_disk() 保存到 E 盘

最核心的代码：

```python
buffer.extend(ids)

buffer.append(tokenizer.eos_token_id)

usable_length = (
    len(buffer) // block_size
) * block_size

for offset in range(0, usable_length, block_size):

    yield {
        "input_ids": buffer[
            offset:offset + block_size
        ]
    }

buffer = buffer[usable_length:]
```

### 核心函数

| 函数 | 作用 |
|--------|--------|
| `load_corpus()` | 加载纯文本数据集 |
| `clean_corpus()` | 清洗无效文本 |
| `generate_packed_samples()` | 编码、拼接、分块 |
| `build_pretraining_dataset()` | 构造 DatasetDict |
| `validate_dataset()` | 检查数据是否合法 |
| `save_processed_dataset()` | 保存数据和配置 |

**Day 11 的核心：使用 Buffer 和 Generator，避免一次性把所有 Token 放进内存，并生成适合训练的数据集。**

---

## 五、Day 12：真正开始训练

文件：`continued_pretraining.py`

这一天其实没有创造新的训练算法，而是把前面所有内容串联起来，并使用 Trainer 管理训练流程。

```python
# 1. 加载 Day 11 的数据
dataset = load_from_disk(DATASET_PATH)

# 2. 加载模型和 Tokenizer
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)

tokenizer = load_tokenizer()

# 3. 复用 Day 8 的 Collator
collator = build_data_collator(tokenizer)

# 4. 设置训练参数
args = TrainingArguments(...)

# 5. 创建训练器
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    data_collator=collator
)

# 6. 训练前评估
before = trainer.evaluate()

# 7. 正式训练
trainer.train()

# 8. 训练后评估
after = trainer.evaluate()

# 9. 保存模型
trainer.save_model(...)
```

### `trainer.train()` 内部究竟发生了什么？

Dataset

Day 11 准备的数据

DataLoader + Data Collator

Day 8 的代码

model(\*\*batch)

Day 9 的 Forward

outputs.loss

Day 10 的交叉熵计算

loss.backward()

计算梯度

optimizer.step()

达到梯度累积条件时更新模型参数

scheduler.step()

调整学习率

继续读取下一个 Batch

**Day 12 的核心：学会使用 Trainer，将数据处理、模型预测、Loss 计算、梯度更新、评估和保存串联起来。**

---

# 六、最重要的部分：整体代码调用关系

你现在的四份代码并不是每一份都必须参与正式训练。

模块一

模型与 Tokenizer

模块二 Day 8

Data Collator

```svg
<svg viewBox="0 0 320 35" width="100%" xmlns="http://www.w3.org/2000/svg"><path d="M80 0 V15 H240 V0 M160 15 V33" stroke="currentColor" stroke-opacity=".5" stroke-width="1.5" fill="none" /><path d="M156 28 L160 34 L164 28" stroke="currentColor" fill="none" stroke-opacity=".5" /></svg>
```

**Day 9 · language_modeling.py**

加载模型、Tokenizer、验证 Forward

```svg
<svg viewBox="0 0 320 35" width="100%" xmlns="http://www.w3.org/2000/svg"><path d="M160 0 V15 H80 V33 M160 15 H240 V33" stroke="currentColor" stroke-opacity=".5" stroke-width="1.5" fill="none" /><path d="M76 28 L80 34 L84 28 M236 28 L240 34 L244 28" stroke="currentColor" fill="none" stroke-opacity=".5" /></svg>
```

**Day 10**

causal_lm_loss.py

独立 Loss 验证实验

(不直接参与正式训练)

**Day 11**

pretraining_data.py

生成并保存训练数据

```svg
<svg viewBox="0 0 320 35" width="100%" xmlns="http://www.w3.org/2000/svg"><path d="M240 0 V15 H160 V33" stroke="currentColor" stroke-opacity=".5" stroke-width="1.5" fill="none" /><path d="M156 28 L160 34 L164 28" stroke="currentColor" fill="none" stroke-opacity=".5" /></svg>
```

**Day 12 · continued_pretraining.py**

加载 Day 11 数据、复用 Day 9 Tokenizer 与 Day 8 Collator，使用 Trainer 完成训练。

所以真正运行一次持续预训练，只需要依次运行：

```powershell
python module03_pretraining/pretraining_data.py

python module03_pretraining/continued_pretraining.py
```

Day 9 和 Day 10 主要用于理解底层机制和验证训练接口。其中 Day 9 的部分函数会被后续代码导入复用，Day 10 则是独立的算法正确性验证脚本。

---

# 七、完整数据流动：从文本到模型参数更新

假设 Batch Size 为 2，序列长度为 5，词表大小为 100。

| 阶段 | 数据内容 | Shape / 类型 |
|--------|--------|--------|
| 原始语料 | 文章、文本 | `DatasetDict` |
| Tokenization | Token IDs | `list[int]` |
| Packing | 分块后的 Token IDs | `DatasetDict` |
| DataLoader | 多条训练样本 | `list[dict]` |
| Data Collator | `input_ids` | `[2, 5]` |
| Data Collator | `attention_mask` | `[2, 5]` |
| Data Collator | `labels` | `[2, 5]` |
| Model Forward | `logits` | `[2, 5, 100]` |
| Shift | `shift_logits` | `[2, 4, 100]` |
| Shift | `shift_labels` | `[2, 4]` |
| Reshape | `flat_logits` | `[8, 100]` |
| Reshape | `flat_labels` | `[8]` |
| Cross Entropy | `loss` | 标量 |
| Backward | 梯度 | 与对应参数形状相同 |
| Optimizer | 更新后的参数 | 模型权重 |

这张表就是整个模块三最值得保存的内容。

---

## 八、哪些代码是真正需要掌握的？

| 知识与代码 | 重要程度 |
|--------|--------|
| Next Token Prediction | P0 必须理解 |
| Logits 与 Labels Shift | P0 必须理解 |
| Cross Entropy、Ignore Index | P0 必须掌握 |
| Attention Mask 与 Loss Mask | P0 必须区分 |
| Buffer、Packing、Chunking | P0 必须掌握 |
| `Trainer`、`TrainingArguments` | P0 必须会用 |
| Gradient Accumulation | P0 必须理解 |
| Gradient Checkpointing | P0 必须理解 |
| Validation Loss、PPL | P0 必须理解 |
| 数据验证、实验记录 | P1 工程能力 |
| 逐 Token 打印预测结果 | P2 调试工具 |

不用刻意记住每一个打印函数和检查函数，重点掌握核心算法与数据流。

---

## 九、模块三与后续模块的关系

你有没有发现，其实后面学习 SFT、LoRA、QLoRA，并不会推翻今天的训练流程。

| 模块 | 主要改变什么 |
|--------|--------|
| 模块三：持续预训练 | 使用纯文本、全文 Loss、全参数训练 |
| 模块四：SFT | 改变训练数据格式与 Loss Mask |
| 模块五：LoRA | 改变哪些模型参数参与训练 |
| 模块六：QLoRA | 改变基础模型权重的存储精度及微调方式 |
| 模块七：综合实战 | 将所有技术整合成可复现项目 |

底层依然是：

```python
outputs = model(**batch)

loss = outputs.loss

loss.backward()

optimizer.step()
```

**模块三建立的就是整个大模型训练体系的主干。后面的模块，都是在这条主干上改变数据、训练目标、参数更新方式和显存优化策略。**

理解了这条逻辑，后面学习 SFT、LoRA 和 QLoRA 就不会觉得它们是一个个孤立的新技术了。

---

其实你之前学的完全正确，**Softmax 转换出来的概率，本身就是条件概率。**

举个例子，输入模型：

```python
text = "我喜欢"
```

经过模型 Forward 得到最后一个位置的 Logits，再经过 Softmax：

```text
我喜欢
   ↓
Transformer + LM Head
   ↓
Logits
   ↓
Softmax
   ↓
学习：0.6
运动：0.3
音乐：0.1
```

这里的 0.6 实际上就是：

\[
P(\text{学习}\mid\text{我喜欢})=0.6
\]

为什么叫条件概率？因为这个概率是在**已知前文为“我喜欢”这一条件下**计算出来的。

如果改变输入，变成“我讨厌”，那么即使模型参数不变，计算出来的 Logits 和概率也会发生变化。

所以两者只是不同的描述角度：

| 角度 | 描述 |
|--------|--------|
| 代码实现 | Transformer → Logits → Softmax |
| 数学原理 | 计算给定上下文的条件概率分布 |

**并不存在额外计算条件概率的步骤。** 你之前学习的整个 Forward + Softmax 过程，就是在计算：

\[
P_\theta(x_{t+1}\mid x_1,\ldots,x_t)
\]

其中 \(\theta\) 就是模型的参数。

---

这个报错很简单，你当前的 `pytorch1` 虚拟环境中没有安装 `accelerate` 库，不是代码写错了。

直接在 PowerShell 终端执行：

```powershell
& "E:\Dev\envs\pytorch1\Scripts\python.exe" -m pip install accelerate
```

安装完成后重新运行 Day 12 的代码即可。

### 为什么需要 accelerate？

`accelerate` 是 Hugging Face 提供的训练辅助库，`Trainer` 依赖它实现：

- CPU、GPU 设备管理；
- FP16、BF16 混合精度训练；
- 梯度累积；
- 多 GPU 分布式训练。

调用关系可以简单理解为：

```text
Trainer
   ↓
Accelerate
   ↓
PyTorch
   ↓
CPU / GPU
```

另外，记得在项目根目录的 `requirements.txt` 中新增一行：

```text
accelerate
```

这样以后迁移项目、重新配置环境时就不会遗漏这个依赖。

**其他代码不需要修改，也不需要重新安装 PyTorch。**

---

这是 **Transformers 版本更新导致的 API 不兼容**，不是你的训练逻辑有问题。

从输出看，前面的步骤已经成功：

- Tokenizer 加载成功。
- Day 11 保存的数据加载成功（训练集 655 条，验证集 62 条）。
- Qwen 模型权重加载成功。
- 在初始化 `TrainingArguments` 时发生报错。

修改 `continued_pretraining.py` 中的两个地方即可。

## 1. 删除 `save_safetensors`

找到 `build_training_args()` 中的：

```python
save_strategy="epoch",
save_total_limit=1,
save_safetensors=True,
```

修改为：

```python
save_strategy="epoch",
save_total_limit=1,
```

直接删除 `save_safetensors=True` 这一行。新版 Transformers 已不接受这个参数。

## 2. 修改 `torch_dtype`

找到 `main()` 中的：

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    local_files_only=True,
    torch_dtype=torch.float32
)
```

修改为：

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    local_files_only=True,
    dtype=torch.float32
)
```

第二处目前只是弃用警告，不是导致程序退出的原因，但可以顺手修正。

## 3. 为什么会出现这个问题？

我查阅了 Hugging Face 官方迁移文档，新版 Transformers 已经统一使用 Safetensors 保存模型权重，不再需要手动指定这一保存选项。

你可以通过以下命令确认当前安装的版本：

```powershell
& "E:\Dev\envs\pytorch1\Scripts\python.exe" -m pip show transformers
```

之前我提供的代码没有完全兼容你的 Transformers 版本。后续 SFT、LoRA、QLoRA 的课程也需要注意版本兼容性。

**现在先修改上述两处，重新运行即可。不需要重新下载模型、重新处理数据或者降级 Transformers。**

---

因为今天是**真正的全参数训练**，而前几天只是模型推理或者数据处理，计算量完全不同。

### 1. 今天的训练量有多大？

根据你的运行结果：

| 参数 | 数值 |
|--------|--------|
| 模型参数量 | 约5亿 |
| 训练样本 | 655条 |
| 验证样本 | 62条 |
| Block Size | 512 |
| Batch Size | 1 |
| 梯度累积 | 8 |
| 训练轮数 | 1 |

单 GPU 下，一轮训练大约需要进行：

- 655次 Forward。
- 655次 Backward。
- 82次模型参数更新。
- 训练前、中（轮末）和训练后共3次验证。

而且开启了 `gradient_checkpointing=True`，虽然节省显存，但反向传播时需要重新计算部分中间结果，因此会更慢。

### 2. 最重要的是检查你有没有使用 GPU

在 PowerShell 执行：

```powershell
& "E:\Dev\envs\pytorch1\Scripts\python.exe" -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

如果输出 `False`，说明你正在使用 CPU 训练，速度会非常慢。

### 3. 如果只是为了跑通训练流程

可以在 `TrainingArguments` 中增加：

```python
max_steps=10,
```

这样只执行10次参数更新，而不是完整训练一轮。

还可以把：

```python
gradient_accumulation_steps=8,
```

修改为：

```python
gradient_accumulation_steps=2,
```

这样能够大幅缩短本次实验时间，但也会改变有效 Batch Size 和训练规模。

**现阶段主要目的是掌握完整的训练工程流程，不是训练出一个性能特别好的模型，没必要消耗大量算力。**

你把 GPU 检查结果和当前训练进度条发给我，我就能判断你的训练速度是否正常。

---

有的，其实我们前面已经实现了数据保存、数据加载、模型加载和模型保存。只是我统一将这些文件放在了 **E 盘的独立目录下，而不是你的 GitHub 项目文件夹中**，所以你在 VSCode 中没有看到。

## 一、目前所有文件的保存位置

\**E\:\**

**huggingface**

模块一：下载的原始模型、Tokenizer 和数据集缓存

hub

datasets

**llm_training_data**

Day 11：处理好的预训练数据

wikitext_qwen

dataset

train

validation

metadata.json

**llm_training_outputs**

Day 12：训练产生的结果

qwen_cpt

checkpoint-xxx

final_model

trainer_state.json

experiment_results.json

**llm-training-lab**

你的 GitHub 项目，只存放代码和相关配置、文档

你直接打开 Windows 文件资源管理器，在地址栏输入对应路径就能查看。

## 二、数据保存与加载

### Day 11：保存数据

`pretraining_data.py` 中：

```python
dataset.save_to_disk(str(DATASET_PATH))
```

保存位置：

```text
E:\llm_training_data\wikitext_qwen\dataset
```

保存的是已经完成 Tokenization、Packing 和 Chunking 的数据。

### Day 12：加载数据

`continued_pretraining.py` 中：

```python
dataset = load_from_disk(str(DATASET_PATH))
```

你刚才终端显示的 655 条训练数据和 62 条验证数据，就是从这里读取的。

因此 Day 12 不需要重新进行数据预处理。

## 三、模型加载与保存

### Day 12：训练前加载原始模型

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    local_files_only=True,
    dtype=torch.float32
)
```

这里加载的是模块一下载的原始 Qwen 模型，存放于：

```text
E:\huggingface\hub
```

### Day 12：训练结束后保存新模型

```python
trainer.save_model(str(FINAL_MODEL_DIR))

tokenizer.save_pretrained(str(FINAL_MODEL_DIR))
```

保存位置：

```text
E:\llm_training_outputs\qwen_cpt\final_model
```

**这个文件夹中的模型就是你亲自训练后的模型。** 原始 Qwen 模型不会被覆盖。

以后想使用自己训练的模型，直接：

```python
model_path = r"E:\llm_training_outputs\qwen_cpt\final_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(model_path)
```

就可以了。

## 四、今天的训练结果也会保存吗？

会的，代码中已经实现了。

| 保存内容 | 用途 |
|--------|--------|
| `final_model/` | 训练后的模型，用于后续推理或继续微调 |
| `checkpoint-xxx/` | 保存训练状态，用于断点续训 |
| `experiment_results.json` | 训练前后 Loss、PPL、训练参数、训练日志及依赖版本 |
| `trainer_state.json` | Trainer 的训练状态及历史日志 |

注意，`final_model` 和 `experiment_results.json` 是在训练和训练后评估结束后保存的。如果你现在还在训练中，暂时看不到它们是正常的。

## 五、整体工程逻辑

**模块一**

下载原始模型

原始模型文件

**Day 11**

处理并保存数据

处理后的数据集

```svg
<svg viewBox="0 0 320 40" width="100%" xmlns="http://www.w3.org/2000/svg"><path d="M80 0 V15 H240 V0 M160 15 V36 M155 30 L160 37 L165 30" stroke="currentColor" stroke-opacity=".6" stroke-width="1.5" fill="none" /><text x="172" y="29" font-size="10" fill="currentColor">加载</text></svg>
```

**Day 12：Trainer**

Forward → Loss → Backward → Optimizer

保存

**新模型**

final_model

**实验结果**

experiment_results.json

这就是实际大模型工程中的**数据预处理与模型训练解耦**。

数据处理一次，可以反复进行不同参数的训练实验；模型训练一次，可以反复加载进行推理。

之所以不把这些文件放进 GitHub 项目目录，是因为模型权重、训练数据、Checkpoint 通常非常大。GitHub 主要用于管理代码，而这些大型文件需要单独管理。
