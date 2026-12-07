# Day 12 持续预训练 把 Loss 用来更新模型

## 今天在干什么

加载 Day 11 保存的数据和已有 Qwen 权重，训练前评估，使用 Trainer 全参数训练，再评估并保存模型与实验记录。

## 今天的核心

**Forward → Loss → Backward → Optimizer → Scheduler；把前几天的数据和损失机制接成实际训练闭环。**

## 输入 处理 输出

- 输入：Day 11 的 dataset 和 metadata，以及已缓存的 Qwen/Qwen2.5-0.5B-Instruct。
- 处理：set_seed → load_tokenizer → load_training_data → from_pretrained → build_training_args → Trainer → evaluate(before) → train → evaluate(after) → save_model / save_pretrained / save_state → 保存 JSON。
- 产出：训练后模型、Tokenizer、checkpoint、Trainer 状态、训练前后评估与 experiment_results.json。
- 参数是否更新：是，调用 trainer.train() 更新。

对应代码：[continued_pretraining.py](continued_pretraining.py)。先读本页总结，再对照代码中的同名函数；模块整体逻辑见 [README.md](README.md)。

## 训练类型先分清

从随机权重开始学习大量文本是从零预训练；加载已有权重继续做文本 next-token 训练是持续预训练；基于指令/对话数据训练响应方式是 SFT。当前从 Instruct checkpoint 出发，在 WikiText 上继续做语言建模，不是从零训练，也不是 LoRA 或 SFT。小规模实验不保证通用或对话能力改善，还可能出现能力遗忘。

Day 9–10 只检查前向和损失，Day 11 只准备数据；今天 trainer.train() 才执行反向传播和参数更新。没有显式冻结或注入 Adapter，属于全参数训练。

## 加载与检查

load_training_data 使用 load_from_disk，不重复清洗编码。检查 metadata 的模型 ID、Tokenizer 大小与 EOS，并确保 train/validation 存在且非空；另检查 block_size 不超过模型上下文长度。这是基本一致性检查，不是所有数据与模型兼容性的证明。

模型以 FP32 参数加载，Trainer 根据硬件选择 BF16 或 FP16 混合精度。训练时关闭 use_cache，gradient_checkpointing 用重算中间激活换取更低显存；训练完成后恢复 use_cache=True 再保存推理配置。模型权重、梯度、Adam 状态、激活和运行缓存都会占用内存，不能仅按权重文件大小判断训练是否放得下。

## 关键训练参数

| 参数 | 当前代码 | 含义 |
| --- | --- | --- |
| num_train_epochs | 1 | 遍历训练集一轮 |
| per_device_train_batch_size | 1 | 每设备微批大小 |
| gradient_accumulation_steps | 8 | 累积若干微批梯度后更新 |
| learning_rate | 2e-5 | 学习率 |
| optim | adamw_torch | AdamW 优化器 |
| weight_decay | 0.01 | 权重衰减 |
| warmup_steps | 5 | 学习率预热步数 |
| lr_scheduler_type | cosine | 余弦学习率调度 |
| max_grad_norm | 1.0 | 梯度裁剪阈值 |
| eval_strategy / save_strategy | epoch | 按轮验证和保存 |
| save_total_limit | 1 | 限制保留的 checkpoint 数量 |
| dataloader_num_workers | 0 | 当前 Windows 配置 |

有效 Batch Size≈每设备微批×累积步数×设备数，单 GPU 完整累积组为 8。尾部累积组可能不足 8；optimizer step 与 microbatch step 不同。prediction_loss_only=True 避免评估时收集完整词表 logits，减少内存压力。report_to="none" 关闭外部实验平台报告。

## 评估与保存

before 和 after 使用相同验证集，记录 eval_loss，并用 exp(eval_loss) 报告 PPL。验证日志通常是 Trainer 的聚合结果；严格全局逐 Token 指标还需明确有效目标加权口径，尤其存在短尾块时。训练集 Loss 与验证集 Loss 的含义不同，不能只看训练 Loss 就判断泛化。

```text
E:\\llm_training_outputs\\qwen_cpt\\
├── checkpoint-.../          # 按保存策略产生，用于恢复训练状态
├── final_model/             # 最终模型、配置和 Tokenizer
├── trainer_state.json       # Trainer 状态与日志
└── experiment_results.json # before/after、参数、依赖版本和训练日志
```

final_model 和结果 JSON 在训练及训练后评估成功后才写入；中途报错时不能据此声称最终文件已经存在。save_model 不等于完整可断点续训 checkpoint；恢复优化器和调度器状态应使用相应 checkpoint，并显式调用 trainer.train(resume_from_checkpoint=...)。当前 main 没有自动续训逻辑。

原始缓存模型在 E:\\huggingface\\hub，保存到新 final_model 目录不会覆盖原始缓存。之后可用 AutoTokenizer.from_pretrained(final_model路径) 与 AutoModelForCausalLM.from_pretrained(final_model路径) 加载训练后模型。

## 聊天中的运行问题

- 缺少 accelerate：应在实际运行脚本的 Python 环境安装，项目 requirements.txt 也必须包含该依赖。
- save_safetensors 参数报错：本地安装的 TrainingArguments 不接受该参数，当前代码已删除；不能把这条错误泛化为所有 Transformers 版本都不支持。
- torch_dtype 弃用警告：当前训练入口已用 dtype=torch.float32；这与导致退出的 TypeError 是两件事。Day 9 当前仍使用 torch_dtype，可能继续提示弃用。
- 训练慢：反向传播、Adam 更新、多次验证与梯度检查点重算都增加耗时，先确认是否使用 CUDA。调小 max_steps 可做短流程验证，但改变训练规模；累积步数也影响有效 Batch。不能仅凭参数量给出可靠耗时。

聊天日志显示曾加载 655 条训练块、62 条验证块；这是那次数据处理的结果，不是所有环境固定值，也不是训练完成的证据。本次同步没有重新执行完整训练或编造最终 Loss。

## 运行

```powershell
python module03_pretraining/continued_pretraining.py
```

先运行 Day 11 生成持久化数据，再运行 Day 12；需满足模型缓存、依赖与训练硬件要求。

## 课堂概念与语法补充

以下保留聊天中可读取的原理、API 和编写顺序说明；完整可执行代码以同目录 Python 文件为准，避免沿用旧版本课程代码。

# Day 12：Hugging Face 持续预训练实战

模块三 · Continued Pre-training

阶段二学习进度

**11 / 30 天**

今天是模块三的最后一天，也是阶段二第一次真正更新大语言模型的参数。

收到你对代码的新要求。以后代码遵循**必要的工程功能全部保留，但减少重复封装、无意义的打印、过度拆分函数以及冗余注释**。

已经实现的功能直接复用，不再重新写一遍。

今天需要完成的事情：

- 直接加载 Day 11 保存的预训练数据。
- 使用 Hugging Face Trainer 完成全参数持续预训练。
- 记录训练日志，比较训练前后的验证集 Loss 和 PPL。
- 保存模型、Tokenizer、Checkpoint 和实验结果。

---

## 一、通过例子理解持续预训练

假设 Qwen 已经通过大量互联网文本完成了预训练，具备通用语言能力。

现在，我们希望它进一步学习某个专业领域，例如医学、法律或者金融。

我们可以收集这个领域的大量纯文本，继续使用 Next Token Prediction 训练它。

**已经训练好的 Qwen**

具备通用语言能力

**领域纯文本**

专业书籍、论文、文档

**Next Token Prediction**

继续计算 Loss 并更新参数

**持续预训练后的模型**

进一步适应目标语料的分布

这就是 Continued Pre-training（CPT）。

### 1.1 预训练、持续预训练与 SFT 的区别

| 对比 | Pre-training | Continued Pre-training | SFT |
|--------|--------|--------|--------|
| 初始模型 | 随机初始化 | 已训练模型 | 通常为预训练模型或已有指令模型 |
| 数据 | 大规模文本 | 新增文本或领域文本 | 指令与回答 |
| 训练目标 | 学习通用语言规律 | 适应目标数据分布 | 学习遵循指令 |
| Loss | 通常为全文 Loss | 通常为全文 Loss | 全文或回答部分 Loss |
| 算力需求 | 极高 | 取决于模型与数据规模 | 通常相对较低 |

预训练和持续预训练的底层训练机制实际上可以完全相同。

最大的区别在于：

```python
# 从零预训练：随机初始化权重
model = AutoModelForCausalLM.from_config(config)

# 持续预训练：加载已有权重
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
```

这正好对应你 Day 2 学过的知识。

今天继续使用已经下载的 Qwen2.5-0.5B-Instruct 和 Day 11 生成的 WikiText 数据，不额外下载基础模型。

需要说明：正式的领域持续预训练通常会考虑 Base 模型。今天使用 Instruct 模型是为了降低实验成本、保持前面代码和 Tokenizer 一致，并验证完整训练流程，不代表这是最佳的领域适配方案。

---

## 二、设计动机：为什么需要 Trainer？

阶段一学习 PyTorch 时，你已经手写过这样的训练循环：

```python
for epoch in range(num_epochs):

    for batch in train_loader:

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        scheduler.step()
```

但是在真实大模型训练中，还需要考虑：

- 混合精度训练与梯度累积。
- 梯度裁剪、学习率调度。
- 日志记录、验证集评估。
- Checkpoint 保存与断点续训。
- GPU 设备管理及分布式训练。

如果每个项目都重新实现这些功能，工程成本会很高。

Hugging Face 的 `Trainer` 就是为了解决这个问题。

它把已经标准化的训练流程封装起来，让算法工程师更加专注于数据、模型、Loss 和训练策略。

**原生 PyTorch**

**Hugging Face**

Trainer

trainer.train()

Trainer 并没有改变训练的基本数学原理，只是封装了训练流程。

你之前手写 PyTorch 训练循环的知识并没有浪费。恰恰是因为理解了底层流程，现在才能正确使用 Trainer，并在必要时自定义训练逻辑。

---

## 三、专业概念与底层原理

### 3.1 持续预训练的 Loss

持续预训练的损失函数与 Day 10 完全相同：

\[
L=-\frac{1}{N}\sum_{t\in\mathcal M}
\log P_\theta(x_{t+1}\mid x_{\leq t})
\]

昨天我们只计算了 Loss，没有更新参数。

今天 Trainer 会进一步执行：

```python
loss.backward()

optimizer.step()
```

从而更新模型参数。

因此今天没有必要重新实现 Loss 函数，直接使用 `AutoModelForCausalLM` 内置的 Loss 即可。

### 3.2 Gradient Accumulation（梯度累积）

这个你在阶段一已经学过，我们直接看它在 Hugging Face 中如何配置。

```python
per_device_train_batch_size=1

gradient_accumulation_steps=8
```

表示 GPU 每次处理一个 Batch，每处理八次 Micro Batch，再执行一次参数更新（最后不足八次的情况由 Trainer 处理）。

有效 Batch Size 的计算公式：

\[
B_{\text{effective}}
=B_{\text{device}}\times G\times D
\]

其中：

- \(B_{\text{device}}\)：单设备 Batch Size。
- \(G\)：梯度累积次数。
- \(D\)：参与数据并行训练的设备数量。

### 有效 Batch Size 计算器

单 GPU Batch Size

- 1
- 2
- 4
- 8
当前所选项不可用。

GPU 数量

- 1
- 2
- 4
- 8
当前所选项不可用。

梯度累积次数

> **滑块**
>
> 当前值不可用。
>
> **范围：** 1 至 16
>
> **步长：** 1

---

Effective Batch Size

每次更新的 Token 位置（T=512）

完整 Block、完整累积周期下的理论值，实际有效预测目标略少。

这样我们就能够在有限显存下模拟较大的 Batch Size。

### 3.3 Gradient Checkpointing（梯度检查点）

这个机制在后续 LoRA、QLoRA 中也非常重要。

正常训练时，Forward 会保存大量中间激活值，供 Backward 使用。

Gradient Checkpointing 则只保存部分激活值，在反向传播时重新计算其他中间结果。

**普通训练**

保存大量中间激活值，反向传播时直接使用。

---

**Gradient Checkpointing（简化示意）**

只保存部分激活值，其他部分在反向传播时重新计算。

本质上是**用计算时间换取显存空间**。

Hugging Face 中只需要配置：

```python
gradient_checkpointing=True
```

不要将它与保存模型的 Checkpoint 混淆，两者完全不是一回事。

| 概念 | 作用 |
|--------|--------|
| Gradient Accumulation | 降低单次训练所需显存 |
| Gradient Checkpointing | 减少中间激活值的显存占用 |
| Model Checkpoint | 保存训练状态，便于恢复训练 |
| Mixed Precision | 利用低精度计算减少显存和计算开销 |

---

## 四、新函数、新 API 与语法

今天主要学习两个核心 API：`TrainingArguments` 和 `Trainer`。

### 4.1 `TrainingArguments`

它本质上就是一个训练配置对象。

最简单的例子：

```python
from transformers import TrainingArguments

args = TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=1,
    learning_rate=2e-5,
    per_device_train_batch_size=1
)
```

这段代码不会执行训练，只是定义训练参数。

今天需要使用的主要参数如下：

| 参数 | 今天的取值 | 作用 |
|--------|--------|--------|
| `output_dir` | E 盘路径 | 保存训练结果 |
| `num_train_epochs` | 1 | 训练轮数 |
| `per_device_train_batch_size` | 1 | 单设备训练 Batch Size |
| `per_device_eval_batch_size` | 1 | 验证 Batch Size |
| `gradient_accumulation_steps` | 8 | 梯度累积 |
| `learning_rate` | 2e-5 | 学习率 |
| `weight_decay` | 0.01 | 权重衰减 |
| `warmup_steps` | 5 | 前五个更新步逐渐提高学习率 |
| `lr_scheduler_type` | cosine | 余弦学习率调度 |
| `optim` | adamw_torch | AdamW 优化器 |
| `max_grad_norm` | 1.0 | 梯度裁剪 |
| `gradient_checkpointing` | True | 激活值显存优化 |
| `bf16` / `fp16` | 根据硬件选择 | 混合精度训练 |
| `logging_steps` | 5 | 每隔几个更新步记录日志 |
| `eval_strategy` | epoch | 每轮结束验证 |
| `save_strategy` | epoch | 每轮结束保存 |
| `save_total_limit` | 1 | 限制 Checkpoint 数量 |
| `prediction_loss_only` | True | 验证时只保留 Loss |
| `report_to` | none | 不启用第三方日志平台 |
| `seed` | 42 | 随机种子 |

这些参数大部分都是你在阶段一已经学习过的训练技巧，现在只是换成 Hugging Face 的配置方式。

### 4.2 `Trainer`

最简单的用法：

```python
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    data_collator=collator
)
```

注意，创建 Trainer 对象之后，训练仍然没有开始。

真正启动训练的是：

```python
trainer.train()
```

这时 Trainer 才会构建训练 DataLoader、优化器和学习率调度器，并执行训练循环。

### 4.3 `trainer.evaluate()`

```python
metrics = trainer.evaluate()

print(metrics)
```

假设返回：

```python
{
    "eval_loss": 2.15,
    "eval_runtime": 12.8,
    "eval_samples_per_second": 8.5
}
```

它会自动使用 `eval_dataset` 进行验证。

我们只需要提取：

```python
loss = metrics["eval_loss"]
```

然后计算 PPL：

```python
import math

ppl = math.exp(loss)
```

这样就能比较训练前后的语言模型预测能力。

### 4.4 `trainer.save_model()`

```python
trainer.save_model("./final_model")

tokenizer.save_pretrained("./final_model")
```

保存之后，可以直接通过：

```python
model = AutoModelForCausalLM.from_pretrained(
    "./final_model"
)
```

加载已经完成持续预训练的模型。

注意，最终模型与训练 Checkpoint 不同。

Checkpoint 通常还包含优化器、学习率调度器和训练状态，因此可以用于断点续训。

```python
trainer.train(
    resume_from_checkpoint="outputs/checkpoint-100"
)
```

### 4.5 `trainer.state.log_history`

Trainer 会保存训练期间记录的日志。

```python
logs = trainer.state.log_history
```

例如：

```python
[
    {
        "loss": 3.12,
        "learning_rate": 0.00002,
        "step": 5
    },
    {
        "loss": 2.89,
        "learning_rate": 0.000018,
        "step": 10
    }
]
```

我们直接将它保存为 JSON 文件即可，不需要重新实现日志系统。

### 4.6 `math.isfinite()`

用于检查普通 Python 数值是否正常。

```python
import math

math.isfinite(2.5)           # True

math.isfinite(float("nan"))  # False

math.isfinite(float("inf"))  # False
```

之前你使用的 `torch.isfinite()` 主要用于 Tensor，这次 Trainer 返回的 Loss 是 Python 浮点数，因此使用 `math.isfinite()`。

---

## 五、站在你的视角：怎么写今天的代码？

### 5.1 先明确最终目标

今天的核心代码其实就是：

```python
trainer = Trainer(...)

before = trainer.evaluate()

trainer.train()

after = trainer.evaluate()

trainer.save_model(...)
```

倒推一下，我们需要准备四个对象：

```python
model

tokenizer

dataset

args
```

而前三个对象对应的加载方式，前面其实都已经实现过。

### 5.2 哪些代码直接复用？

| 来源 | 复用内容 |
|--------|--------|
| Day 8 | `build_data_collator()` |
| Day 9 | `MODEL_ID`、`load_tokenizer()` |
| Day 10 | Loss 与 Perplexity 原理 |
| Day 11 | `DATASET_PATH`、`METADATA_PATH` 和已保存的数据 |

不过今天不能直接复用 Day 9 的 `load_model()`。

因为 Day 9 是 Forward 测试：

```python
model.eval()
```

并且可能直接将整个模型加载为 FP16。

今天采用全参数混合精度训练，先以 FP32 加载模型，再由 Trainer 管理混合精度和设备放置，更适合当前的简单全参数训练方案。

### 5.3 手敲代码顺序

今天只需要编写四个函数，不再进行过度拆分。

| 顺序 | 函数 | 作用 |
|--------|--------|--------|
| 1 | 导包及配置 | 确定模型、训练路径 |
| 2 | `load_training_data()` | 加载 Day 11 数据并检查配置 |
| 3 | `build_training_args()` | 构造训练参数 |
| 4 | `evaluate_model()` | 计算验证 Loss 和 PPL |
| 5 | `main()` | 加载模型、训练、比较、保存 |

其中最重要的是 `build_training_args()` 和 `main()`。

### 5.4 整体数据流

**Day 11：磁盘上的 DatasetDict**

E:\\llm_training_data\\wikitext_qwen\\dataset

load_training_data()

```python
dataset["train"]
dataset["validation"]
```

**模型**

AutoModelForCausalLM

**训练配置**

TrainingArguments

**Trainer**

结合数据、模型、Collator、配置

训练前 evaluate()

**train()**

训练后 evaluate()

**保存模型、日志与实验结果**

---
