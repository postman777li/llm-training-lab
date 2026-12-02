# Datasets 与大模型数据处理

Day 5–8。已整理 Day 5–8 概念与现有代码。

| 学习日 | 主题 | 概念 | 代码 | 状态 |
| --- | --- | --- | --- | --- |
| Day 5 | Hugging Face Datasets | [概念](day05_concepts.md) | [load_datasets.py](load_datasets.py) | 已整理 |
| Day 6 | 数据集预处理 | [概念](day06_concepts.md) | [dataset_processing.py](dataset_processing.py) | 已整理 |
| Day 7 | 大模型数据质量 | [概念](day07_concepts.md) | [data_cleaning.py](data_cleaning.py) | 已整理 |
| Day 8 | 大模型数据组织 | [概念](day08_concepts.md) | [llm_data_pipeline.py](llm_data_pipeline.py) | 已整理 |


## 串联复习

- [完整数据流与中间数据结构](data_flow.md)
- [工程适用范围与后续要求](engineering_notes.md)

Day 8 复用 Day 5 加载、Day 6 的格式转换和 Day 7 清洗分组划分，最终构造 input_ids、attention_mask、labels。当前代码完成到 Batch 与 Packing 利用率比较，尚未执行模型训练。
