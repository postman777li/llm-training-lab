# 模块四 SFT 监督微调

将原始指令数据转换为对话 Token 和回答监督目标，完成微调，再比较微调前后的模型。

| Day | 今天在干什么 | 核心 | 更新参数 |
| --- | --- | --- | --- |
| [13](day13_concepts.md) | 把 Alpaca 的原始指令数据清洗、去重、分组划分，再统一成问答样本。 | SFT 与持续预训练都做下一 Token 预测。SFT 使用指令和参考回答，本模块把监督集中在回答区域。 | 否 |
| [14](day14_concepts.md) | 把 Day 13 的问答字符串转为 Qwen 的对话格式和 Token ID，定位回答从哪个位置开始。 | 同一模板分别编码待回答的 Prompt 和完整对话，校验 Token 前缀，再用 prompt_length 标记切分点。 | 否 |
| [15](day15_concepts.md) | 把不同长度的已编码对话组成训练 Batch，仅保留回答区间的监督。 | Attention Mask 决定哪些输入位置有效，Loss Mask 决定哪些位置作为预测目标。Prompt 保留为可见上下文。 | 否 |
| [16](day16_concepts.md) | 加载 Day 14 数据和原始 Qwen，复用 Day 15 Collator，执行全参数 SFT 并保存训练产物。 | Trainer 封装前向、Loss、反向传播、梯度累积、优化和保存，自定义 Collator 定义监督区域。 | 是 |
| [17](day17_concepts.md) | 用相同验证数据与生成设置，对比微调前后的模型。 | 定量评估衡量参考回答的预测损失，生成对比检查模型在只见问题时能否完成任务。 | 否 |

## 用一条翻译样本串起来

```text
Day 13  instruction / input / output → prompt「将英文翻译成中文\n\nHello」与 completion「你好」
Day 14  user + assistant 消息 → Qwen 模板 → input_ids + prompt_length
Day 15  pad → attention_mask → labels（问题和填充位置设为 -100）
Day 16  Forward → Loss → Backward → Optimizer → 保存 final_model
Day 17  两个模型用同一验证集算 Loss / PPL，再用同样问题生成答案
```

Day 13 和 14 依次准备可复用的数据。Day 15 可以独立检查 Batch，Day 16 和 17 直接复用同一个 Collator。Day 17 要先有 Day 16 的最终模型。模型权重、数据、checkpoint 和实验报告在 E 盘各自的产物目录。

| 产物 | 路径 |
| --- | --- |
| Prompt / Completion 数据 | `E:\llm_training_data\alpaca_sft\dataset` |
| 编码后的对话数据 | `E:\llm_training_data\alpaca_sft\chat_dataset` |
| 微调后的模型和 Tokenizer | `E:\llm_training_outputs\qwen_sft\final_model` |
| 微调前后评估报告 | `E:\llm_training_outputs\qwen_sft\experiment_results.json` |

模块五将复用数据、模板、Loss Mask 和评估流程，改变参与更新的参数范围。
