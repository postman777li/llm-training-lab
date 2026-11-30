# Day 4 · 大模型推理与生成

今天是模块一的最后一天，我们将前三天的知识真正串联起来，让本地下载的 Qwen 模型能够回答我们的问题。

你之前已经手写过 GPT 的文本生成、Temperature、Top-k、Top-p 和 KV Cache，因此今天不再重复大量数学推导，而是重点学习这些机制在真实大模型中的工程实现。

| 学习内容 | 重要程度 |
|--------|--------|
| model.generate() | P0 |
| max_new_tokens | P0 |
| do_sample | P0 |
| temperature、top_k、top_p | P0 |
| repetition_penalty | P1 |
| EOS 终止机制 | P0 |
| KV Cache | P0 |
| Chat Template | P0 |
| 生成结果提取与解码 | P0 |

今日代码：`module01_huggingface/inference.py`

---

## 一、理解大模型的完整推理流程

假设我们向 Qwen 提出一个问题：

```python
text = "什么是人工智能？"
```

从输入问题到模型输出答案，中间需要经过以下步骤：

**用户输入**
什么是人工智能？

**Chat Template**

将问题组织成模型规定的对话格式

**Tokenizer**

将文本转换为 input_ids 和 attention_mask

**model.generate()**

循环执行 Forward、Token 选择、序列拼接

**Tokenizer.decode()**

将生成的 Token ID 转换为文本

**模型回答**
人工智能是一种使计算机能够模拟人类智能的技术……

其中，模型加载是 Day 2 的内容，Tokenizer 是 Day 3 的内容。

今天重点学习中间的 `Chat Template` 和 `model.generate()`。

## 二、model.generate() 到底是什么？

### 2.1 回忆我们之前手写的 GPT

之前我们实现自回归生成时，大致写过这样的代码：

```python
for _ in range(max_new_tokens):

    logits = model(input_ids)

    next_token_logits = logits[:, -1, :]

    next_token = torch.argmax(
        next_token_logits,
        dim=-1,
        keepdim=True
    )

    input_ids = torch.cat(
        [input_ids, next_token],
        dim=1
    )
```

每次循环完成四件事：

1. 执行模型前向传播。
2. 获取最后一个位置的 Logits。
3. 选择下一个 Token。
4. 将新 Token 拼接到原来的序列中。

Hugging Face 已经将完整的文本生成流程封装好了。

```python
output_ids = model.generate(
    input_ids=input_ids,
    max_new_tokens=100
)
```

**`generate()` 本质上就是我们之前手写的自回归生成循环的高级封装。**

真实实现还包含采样策略、KV Cache、终止条件、批量生成等功能。

### 2.2 model() 和 model.generate() 的区别

这个地方一定要区分清楚。

```python
# Day 2 学过
outputs = model(**inputs)

# 今天学习
output_ids = model.generate(**inputs)
```

| 对比 | model() | model.generate() |
|--------|--------|--------|
| 执行过程 | 一次 Forward | 多次迭代 Forward |
| 默认主要输出 | Logits 等模型输出 | 生成后的 Token ID 序列 |
| 是否自动选择下一个 Token | 否 | 是 |
| 是否自动拼接新 Token | 否 | 是 |
| 常见用途 | 训练、计算 Loss | 推理、文本生成 |

所以以后进行模型训练时，我们主要使用 `model()`；进行文本生成时，通常使用 `model.generate()`。

---

## 三、生成参数详解

这些参数的底层原理大部分已经在 Transformer 阶段学习过，所以我们主要关注实际用法。

### 3.1 max_new_tokens

```python
output_ids = model.generate(
    **inputs,
    max_new_tokens=100
)
```

表示最多生成 100 个新 Token，不包含原始输入的 Token。

假设输入长度为 20：

```text
输入 Token：20
最多生成 Token：100
最终序列长度：最多 120
```

注意，100 个 Token 不等于 100 个汉字，也不等于 100 个英文单词。

### 3.2 do_sample

控制模型如何选择下一个 Token。

假设模型经过 Softmax 后得到以下概率：

---

**do_sample=False**

贪心解码（单束生成时），直接选择概率最大的苹果。

**do_sample=True**

根据概率随机采样，其他词也有机会被选中。

```python
# 贪心解码
model.generate(
    **inputs,
    do_sample=False
)
```

```python
# 随机采样
model.generate(
    **inputs,
    do_sample=True
)
```

如果你希望模型输出具有一定多样性，通常会开启 `do_sample`。

### 3.3 temperature

控制概率分布的平滑程度。

公式之前已经学过：

\[
P_i=\frac{\exp(z_i/T)}
{\sum_j\exp(z_j/T)}
\]

其中 \(T\) 就是 Temperature。

下面可以拖动参数，直观观察同一组 Logits 经过不同 Temperature 处理后的概率变化。

**Temperature**

> **滑块**
>
> 当前值不可用。
>
> **范围：** 0.1 至 2
>
> **步长：** 0.1
>
> **刻度标签：** 0.1 — 0.1 · 1 — 1.0 · 2 — 2.0

工程中直接使用：

```python
model.generate(
    **inputs,
    do_sample=True,
    temperature=0.7
)
```

不需要自己实现 Softmax 温度缩放。

### 3.4 top_k 和 top_p

还是之前学过的采样机制。

假设概率分布为：

| Token | 概率 | 累计概率 |
|--------|--------|--------|
| 苹果 | 50% | 50% |
| 香蕉 | 25% | 75% |
| 橘子 | 15% | 90% |
| 西瓜 | 7% | 97% |
| 葡萄 | 3% | 100% |

如果设置：

```python
top_k = 2
```

那么只保留概率最高的两个 Token：苹果、香蕉。

如果设置：

```python
top_p = 0.9
```

那么保留累计概率达到 90% 所需的最小候选集合：苹果、香蕉、橘子。

两种机制都需要对保留的候选概率重新归一化，再执行采样。

```python
model.generate(
    **inputs,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.9
)
```

注意：在这种普通文本生成场景中，Temperature、Top-k、Top-p 都是用于控制采样的参数。关闭采样时，不需要主动设置这些参数。

### 3.5 repetition_penalty

这个参数之前可能接触得比较少。

假设模型生成：

```text
人工智能是一种技术，人工智能是一种技术，
人工智能是一种技术……
```

我们不希望模型一直重复已经生成过的内容。

因此可以对已经出现过的 Token 进行一定程度的惩罚。

```python
model.generate(
    **inputs,
    repetition_penalty=1.1
)
```

其核心处理方式为：

\[
z'_i=
\begin{cases}
z_i/r,&z_i\geq 0\\
z_i\cdot r,&z_i<0
\end{cases}
\]

其中：

- \(z_i\)：已经出现过的 Token 对应的 Logit。
- \(r\)：repetition_penalty。

例如设置 \(r=1.2\)：

| 原始 Logit | 惩罚后 Logit |
|--------|--------|
| 6.0 | 5.0 |
| 3.0 | 2.5 |
| \-2.0 | \-2.4 |

这样就降低了这些 Token 再次被选择的倾向。

- `1.0`：不惩罚。
- 大于 `1.0`：抑制重复。
- 小于 `1.0`：倾向于鼓励重复。

不过参数过大也可能破坏正常表达，因为自然语言本身就需要重复使用一些词汇。

### 3.6 参数总结

| 参数 | 作用 | 本次实验设置 |
|--------|--------|--------|
| max_new_tokens | 最大新增 Token 数量 | 128 |
| do_sample | 是否随机采样 | True |
| temperature | 控制概率分布 | 0.7 |
| top_k | 限制候选 Token 数量 | 50 |
| top_p | 限制候选累计概率 | 0.9 |
| repetition_penalty | 抑制重复 | 1.1 |

这些参数都已经封装在 Transformers 的生成接口中。

---

## 四、EOS：模型什么时候停止生成？

假设：

```python
max_new_tokens = 128
```

难道模型每次都必须生成 128 个 Token 吗？

不是。

因为语言模型还有 EOS（End of Sequence）终止机制。

例如：

```text
人工 → 智能 → 是 → 一种 → 技术 → 。 → EOS
```

当模型生成指定的终止 Token 时，就可以停止继续生成。

你可以通过以下代码查看：

```python
print(tokenizer.eos_token)
print(tokenizer.eos_token_id)
```

还可以查看模型实际使用的生成终止配置：

```python
print(model.generation_config.eos_token_id)
```

模型可以配置一个或多个终止 Token。

因此我们今天不手动指定 EOS，直接使用 Qwen 原本的生成配置。

---

## 五、KV Cache

这部分之前手写 Transformer 时已经学习过，简单回顾即可。

假设已经生成：

```text
I love artificial
```

接下来生成 `intelligence`。

如果没有 KV Cache，每次生成新 Token，都需要重新计算之前 Token 的 K 和 V。

有了 KV Cache，就可以复用之前计算好的 K、V，只计算当前新增 Token 对应的 K、V。

**不使用 KV Cache**

---

**使用 KV Cache**

重新计算

复用缓存

工程中只需要：

```python
model.generate(
    **inputs,
    use_cache=True
)
```

Transformers 会自动管理 KV Cache。

注意，KV Cache 并不意味着完全不需要关注之前的 Token。当前 Query 仍然需要与历史 Key、Value 进行 Attention 计算。

---

# 六、Chat Template（重点新知识）

前面的生成参数基本都是旧知识的工程应用。

**Chat Template 才是今天最值得深入理解的新知识。**

## 6.1 为什么不能直接把问题输入模型？

假设我们直接输入：

```python
text = "什么是人工智能？"
```

语言模型本质上是一个预测下一个 Token 的模型。

它可能继续生成：

```text
什么是人工智能？
什么是机器学习？
什么是深度学习？
```

因为它可能把输入理解为一段需要续写的普通文本。

但是我们希望它知道：

- 这是用户提出的问题。
- 接下来应该由助手回答。
- 当前任务是对话，而不是随意续写。

因此需要按照模型训练时使用的对话格式组织文本。

这就是 Chat Template 的设计动机。

## 6.2 Chat Template 到底是什么？

之前学习 Agent 时，你已经接触过 Messages 格式：

```python
messages = [
    {
        "role": "system",
        "content": "你是一个人工智能助手。"
    },
    {
        "role": "user",
        "content": "什么是人工智能？"
    }
]
```

但大语言模型本身并不认识 Python 字典。

它只认识 Token ID。

因此，这些结构化消息需要转换成一段具有角色标记的字符串。

对于 Qwen2.5，格式大致如下：

System：系统指令

\<&#124;im_start&#124;>system
你是一个人工智能助手。\<&#124;im_end&#124;>

User：用户消息

\<&#124;im_start&#124;>user
什么是人工智能？\<&#124;im_end&#124;>

Assistant：提示模型开始回答

\<&#124;im_start&#124;>assistant

模型在指令微调阶段已经学习过这种对话格式，因此能够根据这些特殊 Token 识别不同角色。

这里也纠正一下 Day 3 的一个示意：Qwen2.5 的常见对话格式使用换行分隔角色与内容，并不需要额外的 `im_sep` 标记。

## 6.3 如何使用 Chat Template？

Transformers 已经帮我们封装了：

```python
tokenizer.apply_chat_template()
```

完整例子：

```python
messages = [
    {
        "role": "system",
        "content": "你是一个人工智能助手。"
    },
    {
        "role": "user",
        "content": "什么是人工智能？"
    }
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print(text)
```

这里有两个重要参数。

### tokenize=False

表示只进行对话模板转换，暂时不进行分词和编码。

返回值是字符串：

```python
print(type(text))

# <class 'str'>
```

然后我们再使用昨天学过的：

```python
inputs = tokenizer(
    text,
    add_special_tokens=False,
    return_tensors="pt"
)
```

之所以设置 `add_special_tokens=False`，是因为 Chat Template 已经按照模型要求组织好了特殊 Token，避免重复添加。

### add_generation_prompt=True

表示在对话末尾添加助手开始回答的标记。

例如 Qwen 会在末尾添加：

```text
<|im_start|>assistant
```

相当于告诉模型：接下来轮到 Assistant 生成回答了。

这也是 Qwen 官方模型示例使用的推理方式。

---

# 七、完整代码之前的新函数与语法讲解

## 7.1 torch.cuda.is_available()

用于判断当前 PyTorch 环境是否能够使用 CUDA。

```python
import torch

print(torch.cuda.is_available())
```

如果输出：

```text
True
```

说明可以使用 CUDA GPU。

否则使用 CPU。

我们可以这样写：

```python
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
```

也可以简写为：

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

这叫 Python 条件表达式（三元表达式）。

## 7.2 `.to(device)`

用于将模型或者数据移动到指定设备。

```python
model = model.to(device)
```

对于 Tensor：

```python
x = torch.tensor([1, 2, 3])

x = x.to(device)
```

对于 Tokenizer 返回的 `BatchEncoding` 对象，也可以直接调用：

```python
inputs = inputs.to(device)
```

它会将内部的 `input_ids`、`attention_mask` 等张量移动到对应设备。

**模型和输入数据必须位于同一个设备上。**

## 7.3 torch.inference_mode()

类似于之前学习的 `torch.no_grad()`。

```python
with torch.inference_mode():
    outputs = model(**inputs)
```

它不记录梯度，并且进一步关闭了一些用于自动求导的内部操作，适合纯推理场景。

## 7.4 Tensor 切片：提取模型新生成的内容

这个地方一定要理解。

假设原始输入：

```python
input_ids = torch.tensor([
    [10, 20, 30]
])
```

执行 `model.generate()` 后：

```python
output_ids = torch.tensor([
    [10, 20, 30, 40, 50, 60]
])
```

为什么生成结果里面还包含了原始输入？

因为对于 Qwen 这样的 Decoder-only 模型，`generate()` 默认返回的是完整序列，而不仅仅是新生成的 Token。

input_ids · Shape \[1, 3\]

output_ids · Shape \[1, 6\]

原始输入

新生成内容

---

output_ids\[:, 3:\] · Shape \[1, 3\]

所以我们需要这样处理：

```python
input_length = input_ids.shape[1]

new_ids = output_ids[:, input_length:]
```

其中：

```python
output_ids[:, input_length:]
```

第一个 `:` 表示保留所有 Batch。

第二个 `input_length:` 表示从原始输入长度对应的位置开始，一直取到最后。

最终得到的就是模型新生成的 Token。

## 7.5 skip_special_tokens=True

解码时忽略特殊 Token。

```python
response = tokenizer.decode(
    new_ids[0],
    skip_special_tokens=True
)
```

这样最终输出的就是正常文本，不会附带对话边界标记等特殊 Token。

---

# 八、Day 4 完整工程代码

今天新增 `inference.py`，之前的三个文件均不需要修改。

```text
llm-training-lab/
├── requirements.txt
├── .gitignore
└── module01_huggingface/
    ├── hf_hub_basics.py
    ├── load_model.py
    ├── tokenizer_practice.py
    └── inference.py
```

## inference.py

```python

import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# ============================================
# 1. 基本配置
# ============================================

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================
# 2. 加载模型与 Tokenizer
# ============================================

def load_model_and_tokenizer():

    print("当前设备:", DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    model = model.to(DEVICE)

    model.eval()

    print("模型加载完成")

    return model, tokenizer

# ============================================
# 3. 构建模型输入
# ============================================

def build_inputs(tokenizer, question):

    messages = [
        {
            "role": "system",
            "content": "你是一个专业的人工智能助手，请简洁准确地回答问题。"
        },
        {
            "role": "user",
            "content": question
        }
    ]

    # 将结构化消息转换为 Qwen 对话格式
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    print("\n========== Chat Template ==========")
    print(text)

    # 将文本转换为模型输入
    inputs = tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt"
    )

    # 将输入移动到模型所在设备
    inputs = inputs.to(DEVICE)

    print("\n========== 模型输入 ==========")
    print("Input IDs:", inputs["input_ids"])
    print("Input Shape:", inputs["input_ids"].shape)

    return inputs

# ============================================
# 4. 模型生成
# ============================================

def generate_response(model, tokenizer, inputs):

    with torch.inference_mode():

        output_ids = model.generate(
            **inputs,

            # 最大生成长度
            max_new_tokens=128,

            # 开启随机采样
            do_sample=True,

            # 采样策略
            temperature=0.7,
            top_k=50,
            top_p=0.9,

            # 重复惩罚
            repetition_penalty=1.1,

            # 开启 KV Cache
            use_cache=True
        )

    print("\n========== 生成结果 ==========")

    print("完整输出 Shape:", output_ids.shape)

    # 获取原始输入序列长度
    input_length = inputs["input_ids"].shape[1]

    # 去掉原始输入，只保留新增 Token
    new_ids = output_ids[:, input_length:]

    print("新增 Token IDs:", new_ids)

    print("新增 Token Shape:", new_ids.shape)

    # 将新增 Token 解码为文本
    response = tokenizer.decode(
        new_ids[0],
        skip_special_tokens=True
    )

    return response

# ============================================
# 5. 主函数
# ============================================

def main():

    model, tokenizer = load_model_and_tokenizer()

    question = "什么是 Transformer？"

    inputs = build_inputs(
        tokenizer,
        question
    )

    response = generate_response(
        model,
        tokenizer,
        inputs
    )

    print("\n========== 最终回答 ==========")

    print("用户:", question)
    print("助手:", response)

if __name__ == "__main__":
    main()
```

---

## 九、运行代码

在项目根目录执行：

```bash
python module01_huggingface/inference.py
```

预期结果类似：

```text
当前设备: cuda
模型加载完成

========== Chat Template ==========

<|im_start|>system
你是一个专业的人工智能助手，请简洁准确地回答问题。<|im_end|>
<|im_start|>user
什么是 Transformer？<|im_end|>
<|im_start|>assistant

========== 模型输入 ==========

Input IDs: tensor([[...]], device='cuda:0')
Input Shape: torch.Size([1, T])

========== 生成结果 ==========

完整输出 Shape: torch.Size([1, ...])
新增 Token IDs: tensor([[...]])
新增 Token Shape: torch.Size([1, ...])

========== 最终回答 ==========

用户: 什么是 Transformer？
助手: Transformer 是一种基于注意力机制的神经网络架构……
```

由于我们使用了随机采样，每次运行的回答可能不同。

我没有在你的本地环境执行这份代码，以上为示意结果。设备选择采用了自动检测 CUDA 的方式，如果显存不足，可以先将 `DEVICE` 手动改为 `"cpu"`。模型权重仍然复用 Day 1 下载到 E 盘的缓存。

另外，这次使用的是 0.5B 小模型，回答质量可能不高，这是正常的，今天主要验证工程流程。

---

# 十、模块一完成总结

至此，我们完成了模块一全部四天的课程。

## 整个模块最核心的代码

其实学完这四天，以后你想在本地运行一个新的开源语言模型，核心代码就是下面这些：

```python
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(MODEL_ID)

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    text,
    add_special_tokens=False,
    return_tensors="pt"
)

output_ids = model.generate(
    **inputs,
    max_new_tokens=128
)

new_ids = output_ids[:, inputs["input_ids"].shape[1]:]

response = tokenizer.decode(
    new_ids[0],
    skip_special_tokens=True
)
```

以前你是从零手写 Transformer、GPT、训练循环、采样机制和 KV Cache。

现在你已经能够使用 Hugging Face 的工业级封装接口完成这些操作，并且知道这些接口背后的原理。这也是我们之前坚持古法编程学习的意义。

## 下一模块预告

按照原来的 30 天学习规划：

| 天数 | 模块二：Datasets 与大模型数据处理 |
|--------|--------|
| Day 5 | Hugging Face Datasets |
| Day 6 | 数据集预处理 |
| Day 7 | 大模型数据质量 |
| Day 8 | 大模型数据组织与 Sequence Packing |

模块一主要解决模型端的问题，模块二开始解决数据端的问题，为持续预训练、SFT 和 LoRA 微调做好准备。

按照我们最初的约定，**当前窗口只负责模块一，不在这里继续模块二。** 等你完成 Day 4 的代码并上传 GitHub 后，我们再整理模块二的新窗口交接提示词，让后续课程基于同一个仓库继续开发。

## 课后追问 本地推理与二维切片

## 1. 这算本地部署模型吗？

算是最基础形式的本地部署，更准确地说叫**本地模型推理（Local Inference）**。

你现在已经将 Qwen 的模型权重下载到了 E 盘，使用自己电脑的 CPU 或 GPU 进行计算，整个生成过程不需要调用远程 API，当所需模型与分词器文件已完整缓存时，可以断网运行。

不过，本地推理和工程化部署还有一定区别。

| 方式 | 实现方式 | 当前是否完成 |
|--------|--------|--------|
| 远程 API 调用 | 调用 DeepSeek 等远程模型 | Agent 阶段已学 |
| 本地模型推理 | Transformers 加载模型并生成文本 | 已完成 |
| 本地模型服务 | 将本地模型封装成 API，供其他程序调用 | 尚未学习 |
| 工业级模型部署 | vLLM、并发处理、显存管理、推理加速 | 尚未学习 |

你现在已经能够在自己的电脑上独立运行一个真正的开源大语言模型了。

## 2. 这份代码的完整流程是什么？

不要被各种函数名搞乱。直接从 `main()` 开始看，整个程序实际上只有三个核心步骤。

### 第一步：加载模型和分词器

```python
model, tokenizer = load_model_and_tokenizer()
```

- `model`：负责预测和生成 Token。
- `tokenizer`：负责文本与 Token ID 之间的转换。

这就是 Day 2 学习的内容。

### 第二步：将问题转换为模型输入

```python
inputs = build_inputs(tokenizer, question)
```

这个函数内部实际上完成了两次转换：

原始问题 question

什么是 Transformer？

构建 messages

\[
  {"role": "system", "content": "你是一个助手"},
  {"role": "user", "content": "什么是 Transformer？"}
\]

apply_chat_template()

\<&#124;im_start&#124;>system
你是一个助手\<&#124;im_end&#124;>
\<&#124;im_start&#124;>user
什么是 Transformer？\<&#124;im_end&#124;>
\<&#124;im_start&#124;>assistant

tokenizer()

{
  "input_ids": tensor(\[\[10, 20, 30, ...\]\]),
  "attention_mask": tensor(\[\[1, 1, 1, ...\]\])
}

最终得到 inputs，数字仅为示意。

这里的 `inputs` 就是 Day 3 学习的 `BatchEncoding` 对象。

到目前为止，模型还没有开始回答问题，只是在准备输入数据。

### 第三步：生成回答

```python
response = generate_response(
    model,
    tokenizer,
    inputs
)
```

这个函数内部又分为三个操作：

```python
# ① 模型生成 Token ID
output_ids = model.generate(**inputs, ...)

# ② 去掉原始输入的 Token
input_length = inputs["input_ids"].shape[1]
new_ids = output_ids[:, input_length:]

# ③ 将新增 Token ID 转换为文字
response = tokenizer.decode(
    new_ids[0],
    skip_special_tokens=True
)
```

### 整体流程总结

**其实整个过程就是：文本 → 数字 → 模型生成新的数字 → 文本。**

## 3. `new_ids = output_ids[:, input_length:]` 是什么语法？

这是 PyTorch 的二维 Tensor 切片语法。

先不考虑大模型，看一个最简单的例子：

```python
import torch

x = torch.tensor([
    [10, 20, 30, 40, 50],
    [60, 70, 80, 90, 100]
])

print(x[:, 3:])
```

输出：

```python
tensor([
    [40, 50],
    [90, 100]
])
```

为什么？

```python
x[:, 3:]
```

逗号前面控制第 0 维，逗号后面控制第 1 维。

- `:`：保留所有行。
- `3:`：从索引 3 开始，保留后面所有列。

### 放回我们的大模型代码

假设用户的问题被编码成：

```python
input_ids = tensor([[10, 20, 30]])

# Shape: [1, 3]
```

模型执行 `generate()` 后：

```python
output_ids = tensor([[10, 20, 30, 40, 50, 60]])

# Shape: [1, 6]
```

注意，Qwen 的 `generate()` 返回的是**原始输入 + 新生成的 Token**。

但我们只想要模型回答，不想把用户的问题也输出一遍。

所以：

```python
input_length = inputs["input_ids"].shape[1]

# input_length = 3

new_ids = output_ids[:, input_length:]

# 等价于
new_ids = output_ids[:, 3:]
```

output_ids

原始输入（不要）

模型回答（保留）

\[:, 3:\]

最终得到：

```python
new_ids = tensor([[40, 50, 60]])
```

最后：

```python
new_ids[0]
```

取出第一个 Batch：

```python
tensor([40, 50, 60])
```

再调用：

```python
response = tokenizer.decode(
    new_ids[0],
    skip_special_tokens=True
)
```

就能得到模型回答的字符串。

**这里没有任何复杂的模型原理，纯粹是在利用 Tensor 切片去掉原始输入，只保留模型新生成的内容。**
