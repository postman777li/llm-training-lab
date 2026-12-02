# Day 6 数据集预处理

对应代码：[dataset_processing.py](dataset_processing.py)。按现有代码及学习规划整理；聊天接口未返回本日原始课程全文。

## filter 与 map

filter 的回调返回布尔值，决定保留哪一行。is_valid 去除 instruction、output 首尾空白后检查非空，允许 input 为空；它不检查答案正确性或全部内容风险。

map 的回调返回新字段。format_sample 将原字段拼接为 text，格式是 Instruction: 指令、可选 Input: 输入、Response: 回答，三部分用换行分隔。返回 {"text": text} 通常保留旧列并增加 text，不会自动删除原列。

## batched=True 的数据结构

普通 map 接收一条 dict；批量 map 接收 dict of lists。例如 {"text": ["abc", "hello"]}，calculate_lengths 返回 {"length": [3,5]}。batch_size=100 是预处理批大小，不是训练 DataLoader 的批大小。

len(text) 计算字符数，不能当作 Token 长度。此步骤用于理解批量 map；训练长度约束应使用 Tokenizer。

## 列删除、打乱与选择

remove_columns 删除 instruction、input、output 后只保留 text 和 length。后续需要原字段时不能直接使用这个最终产物，所以 Day 7 复用 format_sample 等函数，而不是复用 Day 6 删除列后的数据。

shuffle(seed=SEED) 返回打乱后的数据，select(range(min(100,len(dataset)))) 按索引选择最多 100 条供调试。filter 按内容条件选行，select 按行位置选行。不能把调试的 100 条限制默认为正式训练方案。

## 缓存与完整流程

process_dataset 顺序为 filter_dataset → format_dataset → add_length_column → remove_unused_columns → shuffle_and_select。转换通常返回新 Dataset，必须接住返回值。

Datasets 使用指纹与缓存复用部分处理结果；函数依赖外部状态变化时，应检查缓存是否符合预期，必要时以 load_from_cache_file=False 调试。实际实验记录数据版本和预处理参数，并考虑 save_to_disk / load_from_disk 复用处理产物。

统一 Instruction/Response 文本是当前基础练习格式，不是 Qwen 原生 Chat Template。后续 SFT 要使用模型对应的对话模板。

## 运行与对照

```powershell
python module02_datasets/dataset_processing.py
```

跨函数的完整数据变化见 [data_flow.md](data_flow.md)。

