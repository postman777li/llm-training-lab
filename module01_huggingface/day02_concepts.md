# Day 2 Transformers 模型加载

对应代码：[load_model.py](load_model.py)。本日根据规划、本地代码及聊天中关于 from_config 的追问整理；当前可读取的聊天记录没有包含 Day 2 原始课程全文。

## 从文件到模型对象

Day 1 将文件放到磁盘，Day 2 使用 Transformers 把这些文件恢复成可计算的 PyTorch 模型。完整流程是：读取结构配置，选择对应模型实现，创建模型结构，加载参数，加载配套 Tokenizer，编码文本，执行一次前向传播，查看张量形状。

`from_pretrained` 不是“开始预训练”的命令。它的意思是“从已经保存的预训练模型加载”，加载过程中不会自动更新权重。

## Auto 类如何选择模型

Auto 是统一入口，会根据配置中的模型类型选择具体类。使用 Qwen2.5 时，实际得到的模型类可能是 Qwen2Model、Qwen2ForCausalLM，分词器可能是 Qwen2TokenizerFast。具体名称随库版本和模型而变化。

| 入口 | 负责什么 | 典型输出 |
| --- | --- | --- |
| AutoConfig | 加载结构配置对象 | 层数、隐藏维度等属性 |
| AutoTokenizer | 加载匹配的分词器 | 文本编码后的 ID 和 mask |
| AutoModel | 加载不带指定下游任务头的骨干网络 | last_hidden_state |
| AutoModelForCausalLM | 骨干网络加因果语言模型任务头 | logits，可在提供 labels 时计算 loss |
| AutoModelForSequenceClassification | 骨干网络加序列分类头 | 各类别的 logits |

分类头若不是原 checkpoint 中已经训练好的头，可能需要初始化并进行任务训练，不能期待直接得到可靠分类结果。

GPT 类文本生成需要预测下一个 Token 在词表上的分数，所以通常选择 AutoModelForCausalLM。AutoModel 的隐藏向量还没有经过词表投影，不能直接当作每个词的概率。

## 加载配置与权重的区别

```python
config = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True)
```

第一行只读配置，不会加载整套模型权重。第二行读取配置并加载预训练权重。两者都可接受 Hub 仓库 ID 或兼容的本地模型目录，是否联网由缓存与参数决定。

```python
# 根据结构创建模型，参数按初始化规则生成
random_model = AutoModelForCausalLM.from_config(config)
# 创建结构，并加载已经训练好的参数
pretrained_model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
```

这回答了聊天里的追问：from_config 的模型没有恢复预训练权重，from_pretrained 的模型恢复了。随机初始化并不意味着所有张量都用同一种随机分布初始化；关键是没有加载已训练参数。

练习代码将 `config.num_hidden_layers = 1` 后再创建随机模型，是为了减小实验内存占用，不是把原来的预训练模型压缩为一层。修改配置对象也不会自动修改此前已经加载的模型。即使只有一层，词嵌入和输出层仍可能占据较多内存。

## Tokenizer 与模型输入

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
inputs = tokenizer("我喜欢人工智能", return_tensors="pt")
outputs = model(**inputs)
```

Tokenizer 把文本转换为整数 ID；`return_tensors="pt"` 指定 PyTorch Tensor。常见输入是 `input_ids` 和 `attention_mask`。Tokenizer 只编码，不负责“理解问题”或生成答案。

`**inputs` 是 Python 字典式参数展开。例如 `model(**inputs)` 相当于 `model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])`。这与 `tokenizer(...)` 内部使用 `__call__` 是不同的语法概念。

## 一次前向传播的张量形状

设 B 为批大小、T 为输入 Token 数、H 为隐藏维度、V 为模型词表维度。

| 张量 | 形状 | 解释 |
| --- | --- | --- |
| input_ids | [B, T] | 每句话每个位置的整数 ID |
| attention_mask | [B, T] | 标记输入中的有效位置与 padding |
| last_hidden_state | [B, T, H] | 骨干网络每个位置的隐藏表示 |
| logits | [B, T, V] | 每个位置对下一个 Token 的词表分数 |

LM Head 将最后一维从 H 映射到 V。Logits 是未经 Softmax 归一化的分数，不是概率。`outputs.logits[:, -1, :]` 取最后位置的词表分数，可用于选择下一个 Token。

一次 `model(**inputs)` 不会自己不断生成回答；Day 4 的 `generate()` 会封装多步前向传播、选 Token 和拼接序列。

## 推理模式与设备

```python
model.eval()
with torch.no_grad():
    outputs = model(**inputs)
```

`eval()` 切换 Dropout 等层的行为，不会关闭自动求导；`no_grad()` 关闭这段计算的梯度记录，不会替代 eval。推理中通常两者配合。Day 4 使用的 `torch.inference_mode()` 也是推理上下文。

Day 2 当前代码没有主动移动到 GPU，模型和输入通常都在 CPU。若使用 GPU，需要把模型和输入移动到同一设备，例如 `model.to(device)` 和 `inputs.to(device)`。不能只移动其中一个。

## 参数统计与内存

```python
total_params = sum(p.numel() for p in model.parameters())
print(f"{total_params / 1e6:.2f}M")
```

`numel()` 是张量元素个数，求和得到模型参数量。参数量、模型文件大小、推理时内存占用不是同一个数字。FP32 单参数约 4 字节，此外还需要运行时中间张量等空间。训练还会增加梯度和优化器状态开销。

代码分别加载 AutoModel 与 AutoModelForCausalLM，观察实际类型、参数量及输出形状。`del model` 删除引用，实际内存回收由引用与运行时机制决定。

## 运行与重点观察

```powershell
python module01_huggingface/load_model.py
```

需要先完成 Day 1 下载，否则 local_files_only 会因缓存不全失败。执行顺序：load_config → load_tokenizer → inspect_base_model → inspect_causal_lm → inspect_random_model。

重点比较隐藏表示的最后一维 H 与 logits 的最后一维 V，查看打印的 LM Head，理解随机模型与预训练模型可以结构相似但能力完全不同。当前已将配置加载参数中的 `ocal_files_only` 修正为 `local_files_only`。

## 复习检查

1. AutoConfig 加载成功意味着模型权重加载了吗？
2. 为什么生成文本选择 AutoModelForCausalLM？
3. from_config 与 from_pretrained 的核心差别是什么？
4. [B, T, H] 与 [B, T, V] 分别代表什么？
5. eval 与 no_grad 为什么不能互相替代？

参考：[Auto Classes](https://huggingface.co/docs/transformers/model_doc/auto)、[模型加载](https://huggingface.co/docs/transformers/main_classes/model)。
