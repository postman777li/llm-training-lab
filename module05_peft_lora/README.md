# 模块五 PEFT 与 LoRA

沿用模块四的对话数据、回答掩码和 SFTTrainer，学习如何仅训练低秩分支，并以 Adapter 或合并模型的形式交付。

| Day | 今天在干什么 | 核心 |
| --- | --- | --- |
| [18](day18_concepts.md) | 加载缓存的 Qwen，分别统计全参数微调和注入 LoRA 后的参数量与估算内存。 | PEFT 冻结大部分预训练参数，通过少量可训练参数适配任务。SFT 描述训练目标，PEFT 描述参数更新方式，LoRA 是一种 PEFT 方法。 |
| [19](day19_concepts.md) | 用 PyTorch 手写 LoRALinear，在已知的低秩目标上验证初始化、梯度和冻结行为。 | 保持 $W$ 冻结，学习低秩增量 $\Delta W=BA$，前向为 $W x+(\alpha/r)B(Ax)$。 |
| [20](day20_concepts.md) | 检查 Qwen 第一个 Transformer Block 的线性层，注入 LoRA，并打印 Q 投影层中的原始层与两个低秩矩阵。 | target_modules 决定改哪些层，r 决定每层的容量，alpha/r 决定标准 LoRA 分支的缩放。 |
| [21](day21_concepts.md) | 复用模块四的对话数据和 Loss Mask，训练注入 LoRA 的 Qwen，保存 Adapter、Tokenizer 与指标。 | 回答区域的 SFT 目标保持一致，优化器只更新低秩分支。基础网络仍参与前向和必要的梯度传播。 |
| [22](day22_concepts.md) | 加载基础模型与 Day 21 Adapter，对比开关 Adapter 时的生成，再验证合并并保存完整模型。 | 可单独管理 Adapter，也可把增量折叠进基础权重。合并后的模型可以直接加载，功能等价用固定输入和数值容差验证。 |

## 工程顺序

```text
Day 18  比较全参数与 LoRA 的开销
Day 19  用合成任务验证 BA 的形状、初始化与梯度
Day 20  在 Qwen 的 Q、V 投影上注入 A、B
Day 21  复用 SFT 数据和掩码训练，保存 final_adapter
Day 22  重新加载 Adapter，比较生成，合并并验证 logits，保存 merged_model
```

Day 18–20 可独立跑来理解机制。Day 21 需要缓存的基础模型及 Day 14 已保存的 Chat Dataset。Day 22 需要 Day 21 成功保存的 Adapter。训练与推理产物位于 `E:\llm_training_outputs\qwen_lora`。安装依赖后从仓库根目录运行对应 Python 脚本。
