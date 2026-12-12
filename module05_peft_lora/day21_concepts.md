# Day 21 LoRA 大模型微调实战

## 今天在干什么

复用模块四的对话数据和 Loss Mask，训练注入 LoRA 的 Qwen，保存 Adapter、Tokenizer 与指标。

## 今天的核心

回答区域的 SFT 目标保持一致，优化器只更新低秩分支。基础网络仍参与前向和必要的梯度传播。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| 原始 Qwen、Day 14 的 Chat Dataset、Day 15 Collator 和 Day 20 LoRA 配置。 | final_adapter、checkpoint、训练与评估指标，以及 CUDA 已分配内存峰值。 | 是，只更新 LoRA 参数 |

## 训练数据、配置与结果

```text
Chat Dataset → completion-only Collator → LoRA Qwen 前向
→ 回答 Token 的交叉熵 → Backward → AdamW 更新 A、B
→ 验证 → 保存 Adapter 和训练指标
```

脚本主动用 PEFT 注入，再把包装后的模型交给 `SFTTrainer`。首个 Batch 检查因果移位后存在未屏蔽的 label。本次配置含 20 个优化器更新步、单设备微批大小 1、梯度累积 8、学习率 1e-4。学习率是实验起点，效果需结合验证指标。Day 16 的同一配置工厂接受输出目录和学习率，默认仍为原 SFT 的目录及 2e-5。

非重入式梯度检查点 `use_reentrant=False` 用于冻结权重时的梯度传播。不要把训练前向整体放进 `torch.no_grad()`，否则新增分支也无法获得梯度。冻结 W 主要省去其参数梯度和优化器状态，基础权重和激活依然占用显存。CUDA 时重置峰值统计并记录 `max_memory_allocated`，指标是 PyTorch 已分配内存的峰值，和 nvidia-smi 或保留内存口径不同。

训练前后的数据契约沿用 SFT。训练保存到 `E:\llm_training_outputs\qwen_lora`，`final_adapter` 中的配置与权重交给 Day 22。这里的输出路径和指标字段是代码约定。

对应实现见 [lora_training.py](lora_training.py)。
