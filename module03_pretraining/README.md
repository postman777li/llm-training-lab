# 模块三 预训练与语言模型训练机制

这四天围绕同一个目标：把原始文本变为训练样本，用模型预测下一个 Token，计算误差，再更新参数并保存结果。当前已同步 Day 9–12 代码与概念；代码同步不等于本次已完成训练。

## 每天在干什么 核心是什么

| Day | 今天做什么 | 核心问题 | 产出 | 更新参数 |
| --- | --- | --- | --- | --- |
| [9](day09_concepts.md) | 用少量文本构造训练 Batch，送入已有 Qwen 模型，检查每个位置预测下一个 Token 的分数。 | Next Token Prediction：位置 t 的 logits 描述给定前缀 x≤t 后，下一个 Token 的条件分布。 | 带 EOS 的 features、input_ids/attention_mask/labels 三个 Tensor、logits 与模型自带 Loss。 | 否 |
| [10](day10_concepts.md) | 复用 Day 9 的 Batch 与模型输出，手动实现移位交叉熵，并与 Hugging Face 自带 Loss 比较。 | 正确对齐 logits[t] 与 labels[t+1]，只在有效目标上计算平均负对数概率。 | 手算平均 Loss、逐 Token Loss、有效目标统计、HF 一致性检查及 PPL。 | 否 |
| [11](day11_concepts.md) | 读取 WikiText 的 train/validation，清洗、编码、跨批次拼接与分块，检查数据后保存到磁盘供 Day 12 直接加载。 | 预处理与训练解耦；Buffer 保留跨批次余数，分别在各 split 内构造连续 Token 块。 | Packed DatasetDict、统计信息、dataset 目录及 metadata.json。 | 否 |
| [12](day12_concepts.md) | 加载 Day 11 保存的数据和已有 Qwen 权重，训练前评估，使用 Trainer 全参数训练，再评估并保存模型与实验记录。 | Forward → Loss → Backward → Optimizer → Scheduler；把前几天的数据和损失机制接成实际训练闭环。 | 训练后模型、Tokenizer、checkpoint、Trainer 状态、训练前后评估与 experiment_results.json。 | 是 |

## 按工程执行顺序串起来

```text
Day 11：WikiText → 清洗 → Tokenization → EOS 拼接 → Buffer 分块
        → DatasetDict → 数据检查 → save_to_disk + metadata.json
                                            ↓
Day 12：load_from_disk → Data Collator → input_ids / attention_mask / labels
                                            ↓
Day 9 原理：模型 Forward → logits [B,T,V]，每个位置预测下一个 Token
                                            ↓
Day 10 原理：shift logits / labels → Cross Entropy → Loss
                                            ↓
Day 12：Backward → 梯度累积 → Optimizer → Scheduler
        → 验证集评估 → checkpoint → final_model + 实验结果
```

学习顺序是 Day 9→10→11→12，实际正式训练应先运行 Day 11 准备数据，再运行 Day 12。Day 9–10 的脚本用于检查预测机制与损失，不是 Day 12 每次启动时必须单独先执行的步骤。Day 12 使用模型内部 Loss，不会逐条调用 Day 10 手算诊断函数。

## 代码之间怎样复用

- [language_modeling.py](language_modeling.py)：复用 Day 8 分词器配置和 Collator，构造及验证 Batch。
- [causal_lm_loss.py](causal_lm_loss.py)：复用 Day 9 模型与 Batch，对比手算 Loss 和模型 Loss。
- [pretraining_data.py](pretraining_data.py)：复用 Day 9 Tokenizer、Day 8 Collator；构建并保存 WikiText 分块数据。
- [continued_pretraining.py](continued_pretraining.py)：复用模型 ID、Tokenizer、Day 11 路径和 Day 8 Collator；由 Trainer 管理训练。

## 数据 模型 结果在哪里

| 内容 | 当前代码中的位置 |
| --- | --- |
| 原始模型与 Tokenizer 缓存 | E:\\huggingface\\hub |
| 原始数据缓存 | E:\\huggingface\\datasets |
| Day 11 持久化数据 | E:\\llm_training_data\\wikitext_qwen\\dataset |
| 数据处理参数及统计 | E:\\llm_training_data\\wikitext_qwen\\metadata.json |
| Day 12 最终模型 | E:\\llm_training_outputs\\qwen_cpt\\final_model |
| 训练状态与实验结果 | E:\\llm_training_outputs\\qwen_cpt |

大数据、权重和 checkpoint 不推送 GitHub；GitHub 保存代码、概念与配置。本地工作区继续通过 sparse-checkout 排除所有 .md。

## 复习检查

1. 为什么 Softmax 的输出就是条件概率？
2. 为什么 labels 先复制 input_ids，Loss 计算时再 shift？
3. 为什么统计平均 Loss 时不能把 Padding 算进分母？
4. 为什么分块余数要跨 tokenizer 批次保留？
5. EOS 能否隔离两篇文本的 Attention？
6. save_to_disk、save_model 与 checkpoint 各自保存什么？
7. 四天里哪一天真正更新模型参数？

聊天中的模块总复盘和运行问题见 [review_and_troubleshooting.md](review_and_troubleshooting.md)。
