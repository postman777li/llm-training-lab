# Day 17 完整 SFT 实验与评估

## 今天在干什么

用相同验证数据与生成设置，对比微调前后的模型。

## 今天的核心

定量评估衡量参考回答的预测损失，生成对比检查模型在只见问题时能否完成任务。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| 原始 Qwen、Day 16 的 final_model、Day 14 编码验证集、Day 13 的固定问题与参考回答。 | 训练前后的 Loss、PPL、有效 Token 数、逐案例生成对比及实验 JSON。 | 否 |

## 对照代码理解

**定量管线。** 加载 Day 14 验证集，用 Day 15 Collator 组成 Batch。模型在 `inference_mode` 下读取问题和参考回答，只有未屏蔽的回答目标计入 Loss。每批的有效目标数为 `(labels[:, 1:] != -100).sum()`。全验证集 Loss = Σ(批平均 Loss × 该批有效目标数) / Σ有效目标数。按批简单平均会让短回答与长回答在统计上拥有相同权重。PPL = exp(Loss)，用于比较同一 Tokenizer、同一验证集和掩码下的结果。

**生成管线。** 取 Day 13 验证集最多 5 条案例，用同一模板渲染 user 消息并添加助手起始标记。以 `do_sample=False`、`max_new_tokens=128` 生成。切除提示前缀后只解码新生成的 Token。每条比较 prompt、reference、before、after。这些案例从 Day 13 原始验证 split 取出，可能包含 Day 14 长度过滤掉的条目，因此案例集合与定量评估集合的口径要分别记录。

`evaluate_model` 一次加载一个模型，完成两项评估后再加载下一个。指标、依赖版本、生成配置和逐例对照保存在 `E:\llm_training_outputs\qwen_sft\experiment_results.json`。

如果验证 Loss 变低，说明该验证集的参考回答在此目标下更易被模型预测。具体能否正确完成翻译、遵循要求或输出所需格式，还要看生成案例，必要时扩大评估集。课堂中的数值只是示意。Day 17 以阅读评估逻辑为主，脚本仅做前向评估和生成。

对应实现见 [sft_experiment.py](sft_experiment.py)。
