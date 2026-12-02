# Day 7 大模型数据质量

对应代码：[data_cleaning.py](data_cleaning.py)。按现有代码及学习规划整理；聊天接口未返回本日原始课程全文。

## 清洗顺序

clean_dataset：filter_dirty_data → deduplicate_dataset → add_token_lengths → filter_by_length。检查空指令、空回答及 Unicode 替换字符 U+FFFD；去重后统计 Token 长度，保留 8–512 Token 的样本。保留率是最终行数除以原始行数，不等于模型训练效果。

## 问题指纹与样本指纹

make_hash 对字段去首尾空白，经 json.dumps(...,ensure_ascii=False) 序列化为字符串，再转 UTF-8，计算 SHA-256。结构化序列化保留字段边界，避免简单拼接的歧义。

prompt_key = hash(instruction,input)，识别问题组。sample_key = hash(instruction,input,output)，识别完整样本。同题不同答案有相同 prompt_key，不同 sample_key。只做精确去重不能发现全部语义近似重复；摘要也不是匿名化保证。

map(add_sample_keys) 添加两列；遍历 dataset["sample_key"]，seen 集合记录已见指纹，keep_indices 保留首次出现行，再用 select 恢复数据。

## Token 长度统计

add_token_lengths 复用 format_sample 添加 text，batched map 编码后计算每条 ID 列表长度。padding=False、truncation=False 是为了获得原始 Token 长度。不能先截断再判断原文是否超长。本日统计不含 Day 8 后添加的 EOS。

## 两个 Dataset 如何配合划分

原 dataset 包含完整问题与答案；key_dataset 仅包含不重复的 prompt_key，一行代表一个问题组。

1. dataset["prompt_key"] 取完整数据的一列，允许重复。
2. sorted(set(...)) 得到顺序稳定的不重复问题键。
3. Dataset.from_dict({"prompt_key": unique_keys}) 构造临时问题组表。
4. 对问题组表调用 train_test_split，得到两组键集合。
5. 遍历原数据每行问题键，收集训练行索引和验证行索引。
6. dataset.select(indices) 恢复完整样本，返回 DatasetDict。

例如原问题键为 [A,A,B,C,C]，训练键 {A,C}，验证键 {B}；训练行是 [0,1,3,4]，验证行是 [2]。同题不会分到两边。问题组按 90/10 分，不保证样本数量也正好 90/10。少于两个问题组会报错。

check_data_leakage 计算 train_keys & validation_keys；空交集只证明当前精确问题键无重叠，不证明不存在语义泄漏。当前实现会读取完整列、保存 seen 集合，大规模数据应考虑分片、外部去重与更完整的质量规则。

## 运行与对照

```powershell
python module02_datasets/data_cleaning.py
```

跨函数的完整数据变化见 [data_flow.md](data_flow.md)。

## 课后追问 分组划分逐步示例

这段代码之所以看起来乱，是因为里面同时存在两个 Dataset：

- `dataset`：真正的训练数据集，包含问题、回答等完整信息。
- `key_dataset`：临时构造的数据集，只包含不重复的问题指纹，专门用于划分问题组。

我们拿一个只有5条数据的例子，从头走一遍，你就能理解了。

## 1. 原始 dataset 长什么样？

为了方便理解，我用 A、B、C 代替很长的 Hash 指纹，并省略其他字段。

**dataset**

| 索引 | instruction | output | prompt_key |
|--------|--------|--------|--------|
| 0 | 什么是AI | 回答1 | A |
| 1 | 什么是AI | 回答2 | A |
| 2 | 什么是LoRA | 回答3 | B |
| 3 | 什么是GPT | 回答4 | C |
| 4 | 什么是GPT | 回答5 | C |

注意，虽然有5条样本，但是只有3个不同的问题。

我们的目的就是让相同问题的样本始终处于同一个集合中。

## 2. 获取不重复的问题指纹

```python
unique_keys = sorted(
    set(dataset["prompt_key"])
)
```

拆开来看。

```python
dataset["prompt_key"]
```

就是获取 Dataset 中 `prompt_key` 这一整列的数据，可以理解为：

```python
["A", "A", "B", "C", "C"]
```

然后通过 `set()` 去重：

```python
set(dataset["prompt_key"])

# 结果
{"A", "B", "C"}
```

再通过 `sorted()` 排序，并转换成列表：

```python
unique_keys = ["A", "B", "C"]
```

到这里，我们只是提取出了所有不同的问题指纹，原始 `dataset` 没有发生任何变化。

## 3. 构造 key_dataset

```python
key_dataset = Dataset.from_dict({
    "prompt_key": unique_keys
})
```

相当于：

```python
key_dataset = Dataset.from_dict({
    "prompt_key": ["A", "B", "C"]
})
```

现在两个 Dataset 分别长这样：

**dataset**

| 索引 | 问题 | 指纹 |
|--------|--------|--------|
| 0 | AI | A |
| 1 | AI | A |
| 2 | LoRA | B |
| 3 | GPT | C |
| 4 | GPT | C |

原始数据集：5条

**key_dataset**

| 索引 | prompt_key |
|--------|--------|
| 0 | A |
| 1 | B |
| 2 | C |

临时数据集：3条

**为什么要构造这个临时 Dataset？**

因为我们希望使用之前学过的 `train_test_split()` 对问题指纹进行随机划分，而不是直接对原始样本进行随机划分。

## 4. 划分 key_dataset

```python
result = key_dataset.train_test_split(
    test_size=0.1,
    seed=SEED
)
```

假设随机划分结果如下：

**key_dataset**
\[A, B, C\]

**train**
\[A, B\]

**test**
\[C\]

此时 `result` 的结构就是之前学过的 `DatasetDict`：

```python
DatasetDict({
    "train": Dataset({
        features: ["prompt_key"],
        num_rows: 2
    }),
    "test": Dataset({
        features: ["prompt_key"],
        num_rows: 1
    })
})
```

接下来：

```python
train_keys = set(
    result["train"]["prompt_key"]
)

validation_keys = set(
    result["test"]["prompt_key"]
)
```

得到：

```python
train_keys = {"A", "B"}

validation_keys = {"C"}
```

现在我们已经决定了：

- 指纹为 A、B 的样本进入训练集。
- 指纹为 C 的样本进入验证集。

但目前还没有真正划分原始数据！

## 5. 回到原始 dataset，获取样本索引

```python
train_indices = []
validation_indices = []

for index, key in enumerate(dataset["prompt_key"]):

    if key in train_keys:

        train_indices.append(index)

    else:

        validation_indices.append(index)
```

这里的：

```python
dataset["prompt_key"]
```

依然是原始数据集的整列指纹：

```python
["A", "A", "B", "C", "C"]
```

而 `enumerate()` 每次会提供索引和对应的指纹。

### 点击下一步，观察 for 循环执行过程

train_keys

**A、B**

validation_keys

**C**

train_indices = \[\]

validation_indices = \[\]

[上一步]  /5  [下一步]

循环结束后：

```python
train_indices = [0, 1, 2]

validation_indices = [3, 4]
```

## 6. 真正划分原始数据集

```python
dataset_dict = DatasetDict({
    "train": dataset.select(train_indices),
    "validation": dataset.select(validation_indices)
})
```

相当于：

```python
dataset_dict = DatasetDict({
    "train": dataset.select([0, 1, 2]),
    "validation": dataset.select([3, 4])
})
```

`select()` 是昨天学过的函数，根据索引获取完整样本。

最终结果：

**训练集 Train**

什么是AI → 回答1

什么是AI → 回答2

什么是LoRA → 回答3

3条完整样本

**验证集 Validation**

什么是GPT → 回答4

什么是GPT → 回答5

2条完整样本

这样，相同的问题就不会同时出现在训练集和验证集中。

## 7. 整个代码流程总结

**dataset**

5条完整样本

**提取指纹并去重**
\["A", "B", "C"\]

**构造 key_dataset**

临时数据集，只有3个问题指纹

**train_test_split()**

决定哪些问题用于训练、哪些用于验证

**遍历原始 dataset**

根据指纹找到对应的样本索引

**dataset.select()**

获取完整样本，完成真正的数据集划分

另外，你可能注意到了，代码中的 `validation_keys` 定义之后并没有使用。因为不在 `train_keys` 中的问题必然属于验证集，所以直接使用 `else` 即可，这个变量实际上可以删除。

**说白了，这整段代码就是先划分问题，再根据问题划分样本，而不是直接划分样本。** 这样做的目的就是降低数据泄漏的风险。
