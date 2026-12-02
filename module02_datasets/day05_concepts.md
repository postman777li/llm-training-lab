# Day 5 Hugging Face Datasets

对应代码：[load_datasets.py](load_datasets.py)。按现有代码及学习规划整理；聊天接口未返回本日原始课程全文。

Dataset 是带字段类型的样本表，DatasetDict 是由 split 名称映射到 Dataset 的容器。当前加载 yahma/alpaca-cleaned 的前 1000 条，字段 instruction、input、output。input 允许为空；instruction 与 output 需有效。固定 SEED=42 有助复现划分，但还需记录数据版本。

## 索引得到什么

```python
sample = dataset[0]             # 一行：dict of values
batch = dataset[:2]            # 两行：dict of lists
keys = dataset["instruction"]  # 一列：可迭代的字段值
train = dataset_dict["train"]  # 一个 Dataset
```

单条数据如 {"instruction": "什么是AI？", "input": "", "output": "人工智能。"}。两行切片如 {"instruction": ["问题一", "问题二"], "input": ["", ""], "output": ["回答一", "回答二"]}；其字典键数是列数，不是样本数。

## 加载和构建

load_dataset(DATASET_ID, split="train[:1000]") 返回指定 split 的 Dataset。这里选取部分样本不保证网络端只下载这部分。省略 split 时通常得到 DatasetDict。num_rows、column_names、features 分别描述行数、字段名、类型。

JSON/JSONL、CSV、Parquet 也可以加载，例如 load_dataset("json", data_files={"train": "train.jsonl"})。Parquet 是列式格式。HF_HOME 和 HF_DATASETS_CACHE 应在导入库前设置。

Dataset.from_list 接收 list of dicts，一项一行；Dataset.from_dict 接收 dict of lists，一键一列且列长一致。

## 划分与流式读取

train_test_split(test_size=0.1, seed=SEED) 返回 train 与 test，代码将 test 重命名为 validation。Day 5 的按行随机划分用于学习 API；Day 7 按问题组划分，减少同题跨集合重复。

streaming=True 通常返回 IterableDataset，用 take(3) 迭代查看。它不同于支持随机访问的 Dataset，不能直接照搬 len、索引和全量打乱操作。Streaming 仍有网络传输、缓冲和潜在缓存开销。

## 函数与工程职责

main 依次执行 load_public_dataset、inspect_dataset、split_dataset、create_custom_dataset、inspect_streaming_dataset。此日负责数据来源和结构检查，没有训练。自定义三条样本属于接口演示；真实项目应明确 schema、版本、许可与 split。

## 运行与对照

```powershell
python module02_datasets/load_datasets.py
```

跨函数的完整数据变化见 [data_flow.md](data_flow.md)。

