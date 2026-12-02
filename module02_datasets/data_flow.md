# 模块二：Datasets 数据流动全流程

## 0. 整体执行流程

Day 8 的 main() 串联了 Day 5–8 的代码。

```text
load_public_dataset()          # Day 5：加载原始数据
        ↓
load_tokenizer()               # 加载分词器
        ↓
configure_tokenizer()          # 配置分词器
        ↓
clean_dataset()                # Day 7：数据清洗
    ├── filter_dirty_data()    # 过滤脏数据
    ├── deduplicate_dataset()  # 数据去重
    ├── add_token_lengths()    # 拼接文本、统计Token长度
    └── filter_by_length()     # 长度过滤
        ↓
split_clean_dataset()          # 划分训练集与验证集
        ↓
check_data_leakage()           # 检查数据泄漏
        ↓
tokenize_dataset()             # Day 8：文本编码
        ↓
build_dataloaders()            # 构造DataLoader
    └── build_data_collator()  # 动态Padding、Labels
        ↓
inspect_batch()                # 查看训练Batch
        ↓
compare_packing()              # 对比Packing效率
    ├── inspect_token_utilization()
    ├── pack_dataset()
    └── inspect_token_utilization()
```

注意：
- 以下使用少量虚拟数据演示。
- A、B、C等代表实际的Hash指纹。
- Token ID、Token长度和划分结果均为示意。
- 实际程序使用1000条Alpaca数据。
- Day 6的process_dataset()没有被整体调用，
  只复用了其中的is_valid()和format_sample()。


---

# 第一阶段：加载原始数据

## 1. load_public_dataset()

文件：load_datasets.py

调用：

```python
dataset = load_public_dataset()
```

内部：

```python
dataset = load_dataset(
    DATASET_ID,
    split=f"train[:{NUM_SAMPLES}]"
)
```

### 输入

Hugging Face Hub上的数据集：

yahma/alpaca-cleaned

### 输出

对象类型：Dataset

假设加载了以下7条数据：

| 索引 | instruction | input | output |
| --- | --- | --- | --- |
| 0 | 什么是AI | "" | 人工智能 |
| 1 | 什么是AI | "" | 人工智能 |
| 2 | 什么是AI | "" | 模拟人类智能 |
| 3 | 什么是GPT | "" | 生成式语言模型 |
| 4 | 什么是LoRA | "" | 参数高效微调 |
| 5 | "" | "" | 你好 |
| 6 | 介绍Transformer | "" | 一段非常长的文本 |

打印整个Dataset：

```python
Dataset({
    features: ['instruction', 'input', 'output'],
    num_rows: 7
})
```

获取单条样本：

```python
dataset[0]
```

结果：

```python
{
    "instruction": "什么是AI",
    "input": "",
    "output": "人工智能"
}
```

获取整列：

```python
dataset["instruction"]
```

内容相当于：

```python
[
    "什么是AI",
    "什么是AI",
    "什么是AI",
    "什么是GPT",
    "什么是LoRA",
    "",
    "介绍Transformer"
]
```

获取前两条数据：

```python
dataset[:2]
```

结果：

```python
{
    "instruction": ["什么是AI", "什么是AI"],
    "input": ["", ""],
    "output": ["人工智能", "人工智能"]
}
```


---

# 第二阶段：加载Tokenizer

## 2. load_tokenizer()

文件：data_cleaning.py

调用：

```python
tokenizer = load_tokenizer()
```

内部：

```python
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    local_files_only=True
)
```

输出：

Qwen2.5-0.5B-Instruct对应的Tokenizer对象。

此时dataset没有发生任何变化。


## 3. configure_tokenizer()

文件：llm_data_pipeline.py

调用：

```python
tokenizer = configure_tokenizer(tokenizer)
```

主要操作：

```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"
```

作用：

1. 确保Tokenizer具有PAD Token。
2. 设置右侧Padding。

此时dataset仍然没有变化。


---

# 第三阶段：数据清洗

## 4. clean_dataset()

文件：data_cleaning.py

调用：

```python
dataset = clean_dataset(dataset, tokenizer)
```

内部执行四个步骤：

```python
dataset = filter_dirty_data(dataset)

dataset = deduplicate_dataset(dataset)

dataset = add_token_lengths(dataset, tokenizer)

dataset = filter_by_length(dataset)
```

下面分别查看每一步的数据变化。


## 4.1 filter_dirty_data()

### 输入

Dataset：

| 索引 | instruction | output |
| --- | --- | --- |
| 0 | 什么是AI | 人工智能 |
| 1 | 什么是AI | 人工智能 |
| 2 | 什么是AI | 模拟人类智能 |
| 3 | 什么是GPT | 生成式语言模型 |
| 4 | 什么是LoRA | 参数高效微调 |
| 5 | "" | 你好 |
| 6 | 介绍Transformer | 超长文本 |

### 内部执行

```python
dataset = dataset.filter(is_clean_sample)
```

filter自动遍历所有样本。

每次向is_clean_sample()传入一条字典：

```python
{
    "instruction": "",
    "input": "",
    "output": "你好"
}
```

is_clean_sample()内部调用：

```python
is_valid(sample)
```

检查instruction和output是否为空，
同时检查是否存在异常编码字符。

该样本返回False，因此被删除。

### 输出

Dataset：

| 新索引 | instruction | output |
| --- | --- | --- |
| 0 | 什么是AI | 人工智能 |
| 1 | 什么是AI | 人工智能 |
| 2 | 什么是AI | 模拟人类智能 |
| 3 | 什么是GPT | 生成式语言模型 |
| 4 | 什么是LoRA | 参数高效微调 |
| 5 | 介绍Transformer | 超长文本 |

变化：

- 样本数量：7 → 6
- 字段数量：不变
- 删除了空指令样本
- Dataset索引重新排列


---

## 4.2 deduplicate_dataset()

### 第一步：生成指纹

内部调用：

```python
dataset = dataset.map(add_sample_keys)
```

add_sample_keys()接收一条样本：

```python
{
    "instruction": "什么是AI",
    "input": "",
    "output": "人工智能"
}
```

内部调用：

```python
prompt_key = make_hash([
    sample["instruction"],
    sample["input"]
])

sample_key = make_hash([
    sample["instruction"],
    sample["input"],
    sample["output"]
])
```

make_hash()内部的数据变化：

```python
# 原始字段列表
["什么是AI", "", "人工智能"]

# strip()去除首尾空白
["什么是AI", "", "人工智能"]

# json.dumps()转换成字符串
'["什么是AI", "", "人工智能"]'

# encode()转换成字节
bytes对象

# sha256()和hexdigest()
"一串64位十六进制Hash字符串"
```

add_sample_keys()返回：

```python
{
    "prompt_key": "A",
    "sample_key": "X"
}
```

map()将这两个字段添加到原始数据中。

### 添加指纹后的Dataset

| 索引 | instruction | output | prompt_key | sample_key |
| --- | --- | --- | --- | --- |
| 0 | 什么是AI | 人工智能 | A | X |
| 1 | 什么是AI | 人工智能 | A | X |
| 2 | 什么是AI | 模拟人类智能 | A | Y |
| 3 | 什么是GPT | 生成式语言模型 | B | Z |
| 4 | 什么是LoRA | 参数高效微调 | C | W |
| 5 | 介绍Transformer | 超长文本 | D | V |

注意：

prompt_key相同：
说明instruction和input相同。

sample_key相同：
说明instruction、input和output都相同
（忽略首尾空白）。

### 第二步：查找重复数据

```python
dataset["sample_key"]
```

内容：

```python
["X", "X", "Y", "Z", "W", "V"]
```

执行：

```python
seen = set()
keep_indices = []

for index, key in enumerate(dataset["sample_key"]):

    if key not in seen:
        seen.add(key)
        keep_indices.append(index)
```

循环过程：

| index | key | 是否重复 | keep_indices |
| --- | --- | --- | --- |
| 0 | X | 否 | [0] |
| 1 | X | 是 | [0] |
| 2 | Y | 否 | [0,2] |
| 3 | Z | 否 | [0,2,3] |
| 4 | W | 否 | [0,2,3,4] |
| 5 | V | 否 | [0,2,3,4,5] |

最终：

```python
keep_indices = [0, 2, 3, 4, 5]
```

执行：

```python
dataset = dataset.select(keep_indices)
```

### 输出

| 新索引 | instruction | output | prompt_key | sample_key |
| --- | --- | --- | --- | --- |
| 0 | 什么是AI | 人工智能 | A | X |
| 1 | 什么是AI | 模拟人类智能 | A | Y |
| 2 | 什么是GPT | 生成式语言模型 | B | Z |
| 3 | 什么是LoRA | 参数高效微调 | C | W |
| 4 | 介绍Transformer | 超长文本 | D | V |

变化：

- 样本数量：6 → 5
- 新增字段：prompt_key、sample_key
- 删除完全重复的样本
- 相同问题但不同回答的样本仍然保留


---

## 4.3 add_token_lengths()

### 第一步：拼接文本

```python
dataset = dataset.map(format_sample)
```

format_sample()来自Day 6。

输入：

```python
{
    "instruction": "什么是AI",
    "input": "",
    "output": "人工智能",
    "prompt_key": "A",
    "sample_key": "X"
}
```

返回：

```python
{
    "text": "Instruction: 什么是AI\nResponse: 人工智能"
}
```

map()会保留原字段，并添加text。

此时单条样本变为：

```python
{
    "instruction": "什么是AI",
    "input": "",
    "output": "人工智能",
    "prompt_key": "A",
    "sample_key": "X",
    "text": "Instruction: 什么是AI\nResponse: 人工智能"
}
```

### 第二步：批量统计Token长度

执行：

```python
dataset = dataset.map(
    tokenize_batch,
    batched=True,
    batch_size=100
)
```

由于开启了batched=True，
tokenize_batch()收到的是多条数据。

假设只传入两条：

```python
batch = {
    "instruction": ["什么是AI", "什么是AI"],
    "input": ["", ""],
    "output": ["人工智能", "模拟人类智能"],
    "prompt_key": ["A", "A"],
    "sample_key": ["X", "Y"],
    "text": [
        "Instruction: 什么是AI\nResponse: 人工智能",
        "Instruction: 什么是AI\nResponse: 模拟人类智能"
    ]
}
```

执行：

```python
encoded = tokenizer(
    batch["text"],
    add_special_tokens=False,
    padding=False,
    truncation=False
)
```

假设得到：

```python
encoded = {
    "input_ids": [
        [11,12,13,14,15,16,17,18,19],
        [21,22,23,24,25,26,27,28,29,30,31]
    ],
    "attention_mask": [
        [1,1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1,1,1,1]
    ]
}
```

统计每条序列的长度：

```python
lengths = []

for ids in encoded["input_ids"]:
    lengths.append(len(ids))
```

返回：

```python
{
    "token_length": [9, 11]
}
```

map()会把长度分别添加到对应样本中。

### 输出Dataset

| 索引 | instruction | prompt_key | token_length |
| --- | --- | --- | --- |
| 0 | 什么是AI | A | 9 |
| 1 | 什么是AI | A | 11 |
| 2 | 什么是GPT | B | 12 |
| 3 | 什么是LoRA | C | 13 |
| 4 | 介绍Transformer | D | 780 |

完整字段：

```python
[
    "instruction",
    "input",
    "output",
    "prompt_key",
    "sample_key",
    "text",
    "token_length"
]
```

变化：

- 样本数量：不变
- 新增字段：text、token_length

注意：

这里虽然调用了Tokenizer，
但是没有保存input_ids，
只保存了Token数量。

因为当前目的只是检查数据长度。


---

## 4.4 filter_by_length()

### 输入

包含token_length字段的Dataset。

执行：

```python
dataset = dataset.filter(is_valid_length)
```

其中：

```python
def is_valid_length(sample):

    length = sample["token_length"]

    return MIN_TOKENS <= length <= MAX_TOKENS
```

当前设置：

```python
MIN_TOKENS = 8
MAX_TOKENS = 512
```

### 输出

| 索引 | instruction | prompt_key | token_length |
| --- | --- | --- | --- |
| 0 | 什么是AI | A | 9 |
| 1 | 什么是AI | A | 11 |
| 2 | 什么是GPT | B | 12 |
| 3 | 什么是LoRA | C | 13 |

变化：

- 样本数量：5 → 4
- 删除780 Token的超长样本
- 字段数量：不变


## 4.5 clean_dataset()最终结果

原始数据经过完整清洗：

```text
7条原始数据
    ↓ 过滤空指令
6条数据
    ↓ 删除重复样本
5条数据
    ↓ 拼接文本、统计Token长度
5条数据
    ↓ 长度过滤
4条有效数据
```

最终返回的仍然是Dataset。


---

# 第四阶段：划分训练集与验证集

## 5. split_clean_dataset()

### 输入

清洗后的Dataset：

| 索引 | instruction | output | prompt_key |
| --- | --- | --- | --- |
| 0 | 什么是AI | 人工智能 | A |
| 1 | 什么是AI | 模拟人类智能 | A |
| 2 | 什么是GPT | 生成式语言模型 | B |
| 3 | 什么是LoRA | 参数高效微调 | C |

### 第一步：提取唯一问题指纹

```python
dataset["prompt_key"]
```

内容：

```python
["A", "A", "B", "C"]
```

执行：

```python
unique_keys = sorted(set(dataset["prompt_key"]))
```

得到：

```python
["A", "B", "C"]
```

### 第二步：构造临时Dataset

```python
key_dataset = Dataset.from_dict({
    "prompt_key": unique_keys
})
```

key_dataset：

| 索引 | prompt_key |
| --- | --- |
| 0 | A |
| 1 | B |
| 2 | C |

注意：

key_dataset只包含问题指纹，
不是完整的训练数据集。

原始dataset仍然有4条完整数据。

### 第三步：划分问题指纹

```python
result = key_dataset.train_test_split(
    test_size=0.1,
    seed=SEED
)
```

假设随机划分结果：

```python
result["train"]["prompt_key"]

# 内容
["A", "B"]
```

```python
result["test"]["prompt_key"]

# 内容
["C"]
```

转换为Set：

```python
train_keys = {"A", "B"}
validation_keys = {"C"}
```

### 第四步：回到原始Dataset获取索引

```python
for index, key in enumerate(dataset["prompt_key"]):

    if key in train_keys:
        train_indices.append(index)
    else:
        validation_indices.append(index)
```

循环过程：

| index | key | 分配结果 |
| --- | --- | --- |
| 0 | A | train |
| 1 | A | train |
| 2 | B | train |
| 3 | C | validation |

最终：

```python
train_indices = [0, 1, 2]

validation_indices = [3]
```

### 第五步：获取完整样本

```python
dataset_dict = DatasetDict({
    "train": dataset.select(train_indices),
    "validation": dataset.select(validation_indices)
})
```

### 输出

对象类型：DatasetDict

```python
DatasetDict({
    train: Dataset({
        features: [...],
        num_rows: 3
    }),
    validation: Dataset({
        features: [...],
        num_rows: 1
    })
})
```

训练集：

| instruction | output | prompt_key |
| --- | --- | --- |
| 什么是AI | 人工智能 | A |
| 什么是AI | 模拟人类智能 | A |
| 什么是GPT | 生成式语言模型 | B |

验证集：

| instruction | output | prompt_key |
| --- | --- | --- |
| 什么是LoRA | 参数高效微调 | C |

注意：

- 总样本数量不变。
- Dataset变成DatasetDict。
- 相同问题不会被分到不同集合。
- test_size=0.1针对问题组，而不是样本数量。


---

## 6. check_data_leakage()

输入：

```python
dataset_dict
```

内部：

```python
train_keys = set(
    dataset_dict["train"]["prompt_key"]
)

validation_keys = set(
    dataset_dict["validation"]["prompt_key"]
)
```

得到：

```python
train_keys = {"A", "B"}

validation_keys = {"C"}
```

检查交集：

```python
overlap = train_keys & validation_keys
```

结果：

```python
set()
```

说明没有相同问题指纹跨集合重复。

这个函数只负责检查和打印结果，
不会修改dataset_dict。

注意：这不能保证不存在语义相似的问题，
也不能排除所有形式的数据泄漏。


---

# 第五阶段：Tokenization

## 7. tokenize_dataset()

文件：llm_data_pipeline.py

调用：

```python
tokenized_dataset = tokenize_dataset(
    dataset_dict,
    tokenizer
)
```

### 输入

DatasetDict。

训练集中的一条数据：

```python
{
    "instruction": "什么是AI",
    "input": "",
    "output": "人工智能",
    "prompt_key": "A",
    "sample_key": "X",
    "text": "Instruction: 什么是AI\nResponse: 人工智能",
    "token_length": 9
}
```

### 第一步：批量编码

```python
encoded = tokenizer(
    batch["text"],
    add_special_tokens=False,
    padding=False,
    truncation=True,
    max_length=MAX_LENGTH - 1
)
```

假设训练集的三条数据编码为：

```python
encoded = {
    "input_ids": [
        [11,12,13,14,15,16,17,18,19],
        [21,22,23,24,25,26,27,28,29,30,31],
        [41,42,43,44,45,46,47,48,49,50,51,52]
    ],
    "attention_mask": [
        [1,1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1,1,1,1],
        [1,1,1,1,1,1,1,1,1,1,1,1]
    ]
}
```

此时：

- 没有Padding。
- 每条序列长度可以不同。
- 没有转换成Tensor。
- 最高长度限制为511。
- 为EOS预留一个位置。

### 第二步：添加EOS

假设EOS Token ID为99。

```python
input_ids = []

for ids in encoded["input_ids"]:

    ids = ids + [tokenizer.eos_token_id]

    input_ids.append(ids)
```

得到：

```python
[
    [11,12,13,14,15,16,17,18,19,99],
    [21,22,23,24,25,26,27,28,29,30,31,99],
    [41,42,43,44,45,46,47,48,49,50,51,52,99]
]
```

函数返回：

```python
{
    "input_ids": input_ids
}
```

### 第三步：删除原始字段

完整map调用：

```python
tokenized_dataset = dataset_dict.map(
    tokenize_batch,
    batched=True,
    batch_size=100,
    remove_columns=dataset_dict["train"].column_names
)
```

remove_columns删除所有原始字段，
但保留tokenize_batch()返回的新字段。

DatasetDict.map()会分别处理train和validation。

### 输出

```python
DatasetDict({
    train: Dataset({
        features: ['input_ids'],
        num_rows: 3
    }),
    validation: Dataset({
        features: ['input_ids'],
        num_rows: 1
    })
})
```

训练集：

```python
tokenized_dataset["train"][0]

# 结果
{
    "input_ids": [11,12,13,14,15,16,17,18,19,99]
}
```

```python
tokenized_dataset["train"][1]

# 结果
{
    "input_ids": [21,22,23,24,25,26,27,28,29,30,31,99]
}
```

变化：

- 样本数量不变。
- 只保留input_ids。
- 已经完成Tokenization。
- 尚未进行Padding。
- 尚未构造Labels。
- 尚未形成训练Batch。

注意：

这里再次调用Tokenizer，
与Day 7的区别在于：

Day 7：为了统计Token长度。
Day 8：为了真正保存训练所需的Token ID。


---

# 第六阶段：构造训练Batch

## 8. build_dataloaders()

调用：

```python
train_loader, validation_loader = build_dataloaders(
    tokenized_dataset,
    tokenizer
)
```

### 第一步：构造Data Collator

```python
data_collator = build_data_collator(tokenizer)
```

build_data_collator()内部：

```python
def build_data_collator(tokenizer):

    def collate_fn(features):

        ...

        return batch

    return collate_fn
```

注意：

这里返回的是collate_fn函数本身，
不是已经处理好的Batch。

此时还没有执行Padding。


### 第二步：创建DataLoader

```python
train_loader = DataLoader(
    tokenized_dataset["train"],
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=data_collator,
    generator=generator
)
```

为了方便演示，下面暂时假设：

```python
BATCH_SIZE = 2
```

实际代码中是4。

此时train_loader是一个DataLoader对象，
还没有真正取出数据。

Dataset本身也没有发生变化。


---

## 9. inspect_batch()

调用：

```python
batch = next(iter(loader))
```

这里才真正触发DataLoader取出数据。

假设当前取出了训练集的前两条样本
（实际训练集启用了shuffle）。

DataLoader首先从Dataset中获取：

```python
features = [
    {
        "input_ids": [
            11,12,13,14,15,16,17,18,19,99
        ]
    },
    {
        "input_ids": [
            21,22,23,24,25,26,27,28,29,30,31,99
        ]
    }
]
```

注意：

这里是list[dict]，
不是dict[list]。

与之前batched map的输入结构不同。

然后DataLoader自动调用：

```python
batch = data_collator(features)
```


## 9.1 collate_fn()：动态Padding

假设PAD Token ID为0。

执行：

```python
batch = tokenizer.pad(
    features,
    padding=True,
    return_attention_mask=True,
    return_tensors="pt"
)
```

两条样本长度分别为10和12。

因此动态Padding到长度12。

结果：

```python
batch = {
    "input_ids": tensor([
        [11,12,13,14,15,16,17,18,19,99, 0, 0],
        [21,22,23,24,25,26,27,28,29,30,31,99]
    ]),

    "attention_mask": tensor([
        [1,1,1,1,1,1,1,1,1,1,0,0],
        [1,1,1,1,1,1,1,1,1,1,1,1]
    ])
}
```

此时：

```python
input_ids.shape
# torch.Size([2, 12])

attention_mask.shape
# torch.Size([2, 12])
```


## 9.2 collate_fn()：构造Labels

执行：

```python
labels = batch["input_ids"].clone()
```

此时：

```python
labels = tensor([
    [11,12,13,14,15,16,17,18,19,99, 0, 0],
    [21,22,23,24,25,26,27,28,29,30,31,99]
])
```

执行：

```python
labels[batch["attention_mask"] == 0] = -100
```

结果：

```python
labels = tensor([
    [11,12,13,14,15,16,17,18,19,99,-100,-100],
    [21,22,23,24,25,26,27,28,29,30,31,99]
])
```

最后：

```python
batch["labels"] = labels
```

### 最终返回的Batch

```python
batch = {
    "input_ids": tensor([
        [11,12,13,14,15,16,17,18,19,99, 0, 0],
        [21,22,23,24,25,26,27,28,29,30,31,99]
    ]),

    "attention_mask": tensor([
        [1,1,1,1,1,1,1,1,1,1,0,0],
        [1,1,1,1,1,1,1,1,1,1,1,1]
    ]),

    "labels": tensor([
        [11,12,13,14,15,16,17,18,19,99,-100,-100],
        [21,22,23,24,25,26,27,28,29,30,31,99]
    ])
}
```

三个Tensor的Shape均为：

```python
torch.Size([2, 12])
```

即：

```text
[batch_size, sequence_length]
```

这就是可以传入Causal LM模型的训练Batch。

```python
outputs = model(**batch)

loss = outputs.loss
```

前提是模型与Batch在同一个设备上。

注意：

1. input_ids是模型输入。
2. attention_mask控制有效注意力上下文。
3. labels是训练目标。
4. labels中的-100不参与Loss计算。
5. Hugging Face的Causal LM内部会进行标签错位。
6. 当前是全文Loss，并非Assistant-only Loss。
7. 今天没有实际调用模型进行训练。


---

# 第七阶段：Sequence Packing

## 10. compare_packing()

这个函数是一个独立的效率对比实验。

它不会修改之前创建的train_loader，
也不会修改原始tokenized_dataset。

执行流程：

```text
tokenized_dataset["train"]
        │
        ├── 普通DataLoader
        │       ↓
        │   计算Token利用率
        │
        └── pack_dataset()
                ↓
            Packed Dataset
                ↓
            Packed DataLoader
                ↓
            计算Token利用率
```

注意：

Packing只对训练集进行，
不会把训练集与验证集拼接在一起。


## 10.1 inspect_token_utilization()

首先计算普通DataLoader的Token利用率。

使用刚才的Batch：

```python
attention_mask = tensor([
    [1,1,1,1,1,1,1,1,1,1,0,0],
    [1,1,1,1,1,1,1,1,1,1,1,1]
])
```

执行：

```python
attention_mask.numel()
```

得到：

```python
24
```

表示总共有24个Token位置。

执行：

```python
attention_mask.sum().item()
```

得到：

```python
22
```

表示有22个有效Token。

因此：

```python
padding_tokens = 24 - 22

# 结果：2
```

```python
utilization = 22 / 24

# 结果：91.67%
```

实际函数会遍历整个DataLoader，
累加所有Batch中的有效Token和总位置，
最后计算整体利用率。


---

## 10.2 pack_dataset()

为了方便观察Packing，
下面另用三个较短的Token序列演示。

实际代码处理的是训练集中的全部序列。

### 输入

Dataset：

```python
dataset[0] = {
    "input_ids": [11,12,99]
}

dataset[1] = {
    "input_ids": [21,22,23,99]
}

dataset[2] = {
    "input_ids": [31,32,99]
}
```

每条数据末尾已经包含EOS。

### 第一步：提取整列input_ids

```python
dataset["input_ids"]
```

内容：

```python
[
    [11,12,99],
    [21,22,23,99],
    [31,32,99]
]
```

### 第二步：拼接所有序列

```python
all_ids = []

for ids in dataset["input_ids"]:
    all_ids.extend(ids)
```

循环过程：

```python
# 第一次
all_ids = [11,12,99]

# 第二次
all_ids = [11,12,99,21,22,23,99]

# 第三次
all_ids = [11,12,99,21,22,23,99,31,32,99]
```

最终：

```python
all_ids = [
    11,12,99,
    21,22,23,99,
    31,32,99
]
```

数据变成了一维Token列表。

### 第三步：按照固定长度分块

为了演示，假设：

```python
BLOCK_SIZE = 5
```

实际代码中为512。

执行：

```python
packed_sequences = []

for start in range(0, len(all_ids), BLOCK_SIZE):

    block = all_ids[start:start + BLOCK_SIZE]

    if len(block) > 0:
        packed_sequences.append(block)
```

第一次循环：

```python
start = 0

block = all_ids[0:5]

# [11,12,99,21,22]
```

第二次循环：

```python
start = 5

block = all_ids[5:10]

# [23,99,31,32,99]
```

最终：

```python
packed_sequences = [
    [11,12,99,21,22],
    [23,99,31,32,99]
]
```

### 第四步：重新构造Dataset

```python
packed_dataset = Dataset.from_dict({
    "input_ids": packed_sequences
})
```

### 输出

```python
Dataset({
    features: ['input_ids'],
    num_rows: 2
})
```

单条样本：

```python
packed_dataset[0]

# 结果
{
    "input_ids": [11,12,99,21,22]
}
```

变化：

- 序列数量：3 → 2
- Token总数量：仍然是10
- 多个短序列变成较长的序列
- 减少Padding需求

注意：

当前实现是简单的连续文本拼接与分块。

EOS只是样本结束标记，
不会自动隔离不同样本之间的Attention。

分块也可能从一个原始样本中间切开。
这适合演示基础预训练数据组织，
并不是严格隔离样本的SFT Packing实现。


---

## 10.3 构造Packed DataLoader

执行：

```python
packed_loader = DataLoader(
    packed_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=data_collator
)
```

假设batch_size为2。

Data Collator接收到：

```python
features = [
    {"input_ids": [11,12,99,21,22]},
    {"input_ids": [23,99,31,32,99]}
]
```

因为两条序列长度相同，
不需要Padding。

最终Batch：

```python
{
    "input_ids": tensor([
        [11,12,99,21,22],
        [23,99,31,32,99]
    ]),

    "attention_mask": tensor([
        [1,1,1,1,1],
        [1,1,1,1,1]
    ]),

    "labels": tensor([
        [11,12,99,21,22],
        [23,99,31,32,99]
    ])
}
```

Tensor Shape：

```python
torch.Size([2, 5])
```

再次调用：

```python
inspect_token_utilization(packed_loader)
```

得到：

```python
total_positions = 10

valid_tokens = 10

padding_tokens = 0

utilization = 100%
```

这里是理想化示例。

Token利用率不等于实际训练速度，
也不等于所有Token都参与Loss。

Causal LM内部的标签错位和样本边界，
仍然会影响真正的训练目标。


---

# 第八阶段：所有数据结构总结

## 1. 不同阶段的数据类型

| 阶段 | 变量 | 类型 |
| --- | --- | --- |
| 加载数据 | dataset | Dataset |
| 数据过滤 | dataset | Dataset |
| 添加Hash指纹 | dataset | Dataset |
| 数据去重 | dataset | Dataset |
| 文本拼接 | dataset | Dataset |
| 长度统计 | dataset | Dataset |
| 长度过滤 | dataset | Dataset |
| 数据集划分 | dataset_dict | DatasetDict |
| Tokenization | tokenized_dataset | DatasetDict |
| 创建DataLoader | train_loader | DataLoader |
| 取出多条样本 | features | list[dict] |
| 动态Padding | batch | BatchEncoding |
| 添加Labels | batch | BatchEncoding |
| Token拼接 | all_ids | list[int] |
| 固定长度分块 | packed_sequences | list[list[int]] |
| Packing完成 | packed_dataset | Dataset |

BatchEncoding是一种类似字典的对象，
可以使用batch["input_ids"]等方式访问数据。


## 2. 不同阶段的字段变化

```text
原始Dataset
{
    instruction,
    input,
    output
}
        ↓
添加Hash指纹
{
    instruction,
    input,
    output,
    prompt_key,
    sample_key
}
        ↓
拼接文本
{
    instruction,
    input,
    output,
    prompt_key,
    sample_key,
    text
}
        ↓
统计Token长度
{
    instruction,
    input,
    output,
    prompt_key,
    sample_key,
    text,
    token_length
}
        ↓
数据集划分
DatasetDict {
    train: Dataset,
    validation: Dataset
}
        ↓
Tokenization并删除原字段
{
    input_ids
}
        ↓
DataLoader取出多条数据
[
    {"input_ids": [...]},
    {"input_ids": [...]}
]
        ↓
Data Collator
{
    input_ids: Tensor,
    attention_mask: Tensor,
    labels: Tensor
}
        ↓
未来传入模型
model(**batch)
```


## 3. 三种特别容易混淆的数据结构

### 普通map()

每次传入一条样本：

```python
{
    "text": "hello"
}
```

返回：

```python
{
    "length": 5
}
```


### batched map()

每次传入多条样本。

结构为字典，每个字段对应一个列表：

```python
{
    "text": ["hello", "world"]
}
```

返回：

```python
{
    "length": [5, 5]
}
```


### DataLoader传入Collator

每次传入多条样本。

结构为列表，每个元素是一条样本字典：

```python
[
    {"input_ids": [1,2,3]},
    {"input_ids": [4,5]}
]
```

返回：

```python
{
    "input_ids": tensor([
        [1,2,3],
        [4,5,0]
    ]),

    "attention_mask": tensor([
        [1,1,1],
        [1,1,0]
    ]),

    "labels": tensor([
        [1,2,3],
        [4,5,-100]
    ])
}
```

这里的0是假设的PAD Token ID。


---

# 第九阶段：模块二最终总结

Day 5：解决数据从哪里来的问题。

Day 6：解决如何转换和处理数据的问题。

Day 7：解决数据质量、去重和数据泄漏的问题。

Day 8：解决如何将数据转换为模型训练Batch的问题。


整个模块最核心的流程：

```text
原始文本
    ↓
Dataset
    ↓
过滤、去重、清洗
    ↓
DatasetDict
    ↓
Tokenizer
    ↓
不同长度的Token ID序列
    ↓
DataLoader
    ↓
Data Collator
    ↓
Dynamic Padding
    ↓
input_ids + attention_mask + labels
    ↓
模型Forward
    ↓
Loss
    ↓
Backward
    ↓
Optimizer Step
```

模块二实际完成到训练Batch的构造。

从模型Forward、Loss计算开始，
就是模块三及后续训练模块的内容。