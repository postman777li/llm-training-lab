# Day 16 TRL 与 SFTTrainer

## 今天在干什么

加载 Day 14 数据和原始 Qwen，复用 Day 15 Collator，执行全参数 SFT 并保存训练产物。

## 今天的核心

Trainer 封装前向、Loss、反向传播、梯度累积、优化和保存，自定义 Collator 定义监督区域。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| 持久化 Chat Dataset、缓存的 Qwen2.5-0.5B-Instruct 及训练配置。 | 微调后的模型和 Tokenizer、checkpoint、指标与 Trainer 状态。 | 是 |

## 对照代码理解

`SFTConfig` 配置最多 20 个优化器更新步。单 GPU 每个微批 1 条，累积 8 个微批再更新，完整累积组的有效 Batch Size 为 8。AdamW 学习率是 2e-5，2 步预热，余弦调度，梯度裁剪为 1.0。第 10、20 步按策略评估和保存，训练返回后再显式评估，checkpoint 保留上限为 1。

数据已经在 Day 14 编码，`dataset_kwargs={"skip_prepare_dataset": True}` 让 SFTTrainer 跳过内部准备，`remove_unused_columns=False` 保留 Collator 需要的 `prompt_length`，`packing=False` 保持单样本边界。Trainer 接收 `processing_class=tokenizer` 和自定义 Collator。首批通过 `labels[:, 1:] != -100` 检查移位后还有监督目标。

模型以 FP32 加载。训练按 GPU 能力选择 BF16 或 FP16，使用梯度检查点减少激活占用，代价是反向传播时重算。训练关闭 KV Cache，保存最终模型前恢复。当前参数规模和训练步数用于学习训练闭环，效果由 Day 17 评估。

`trainer.train()` 执行参数更新。随后 `evaluate()`、`save_model`、`save_pretrained`、`save_metrics`、`save_state` 写入 `E:\llm_training_outputs\qwen_sft`。其中 `final_model` 用于重新加载推理，checkpoint 还承担续训状态的保存。依赖包括 `trl` 和 `accelerate`。

对应实现见 [sft_trainer.py](sft_trainer.py)。
