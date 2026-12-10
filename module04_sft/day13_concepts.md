# Day 13 SFT 基础与指令数据准备

## 今天在干什么

把 Alpaca 的原始指令数据清洗、去重、分组划分，再统一成问答样本。

## 今天的核心

SFT 与持续预训练都做下一 Token 预测。SFT 使用指令和参考回答，本模块把监督集中在回答区域。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| 原始 `instruction`、可选 `input`、`output`。 | 带有 `prompt`、`completion` 的训练集和验证集，以及 `metadata.json`。 | 否 |

## 对照代码理解

用翻译任务举例，原数据是 `{"instruction": "将英文翻译成中文", "input": "Hello", "output": "你好"}`。转成 `{"prompt": "将英文翻译成中文\n\nHello", "completion": "你好"}`。没有额外输入时，prompt 直接使用 instruction。两段文本此时还是字符串，模型的角色格式和 Token 边界在 Day 14 处理。

`load_public_dataset` 读取语料，复用 Day 7 的 `clean_dataset` 做空值检查、精确去重和 Token 长度过滤，再由 `split_clean_dataset` 按问题指纹分组。相同问题的多个回答留在同一 split，随后用 train 与 validation 的问题键交集做检查。精确指纹覆盖完全匹配的规范化问题，近义改写需要另行识别。

`build_sft_dataset` 对两个 split 分别调用 `map(format_sft_sample, remove_columns=...)`，用标准字段替换原字段。输出在 `E:\llm_training_data\alpaca_sft\dataset`，旁边的 `metadata.json` 记录数据源、模型、抽样配置、seed 和各 split 样本数。

对照 Day 12，持续预训练读纯文本分块，通常对所有有效的下一 Token 计算损失。Day 13 保留问题与答案的区别，为后续选择监督区域打基础。两个阶段的数据目录、训练目的和保存模型均可分别管理。

对应实现见 [sft_data_basics.py](sft_data_basics.py)。
