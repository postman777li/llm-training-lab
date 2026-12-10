# Day 15 SFT Loss Mask 与 Data Collator

## 今天在干什么

把不同长度的已编码对话组成训练 Batch，仅保留回答区间的监督。

## 今天的核心

Attention Mask 决定哪些输入位置有效，Loss Mask 决定哪些位置作为预测目标。Prompt 保留为可见上下文。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| Day 14 样本里的 `input_ids` 和 `prompt_length`。 | 形状均为 `[B, T]` 的 `input_ids`、`attention_mask`、`labels`。 | 否 |

## 对照代码理解

`DataLoader` 收集多条样本并传给 `collate_fn`。Collator 只将 `input_ids` 交给 `tokenizer.pad`，按批内最长样本右侧补齐。若无 PAD Token，使用 EOS 作为 PAD。即使两者 ID 相同，仍能通过 attention mask 区分真实 EOS 和填充。

```text
input_ids       [11, 12, 13, 21, 22, PAD]
attention_mask  [ 1,  1,  1,  1,  1,   0]
labels          [-100,-100,-100,21,22,-100]
```

`labels = input_ids.clone()` 后，逐行验证 `0 < prompt_length < len(input_ids)`，再用 `labels[i, :prompt_length] = -100` 屏蔽 Prompt。布尔索引 `labels[attention_mask == 0] = -100` 屏蔽 Padding。修改 labels 不会修改模型输入。因果掩码另外保证位置只能看见自身及前面的 Token。

Causal LM 内部仍将 logits[t] 对齐 labels[t+1]。第一个回答 Token 由最后一个 Prompt 位置预测。训练使用真实前缀作为输入，即 teacher forcing。可以把平均 Loss 写为有效目标的负对数条件概率之和除以有效目标数。当前为单轮 completion-only。多轮 assistant-only 可能有多个不连续的监督区域，不能用单一 prompt_length 表达。

`inspect_batch` 分别解码有效输入和 `labels != -100` 的部分，可确认问题仍在上下文，监督内容只含回答区域及其结束标记。本日检查一批 train 与 validation 样本。

对应实现见 [sft_collator.py](sft_collator.py)。
