# Day 20 LoRA 参数配置与模型注入

## 今天在干什么

检查 Qwen 第一个 Transformer Block 的线性层，注入 LoRA，并打印 Q 投影层中的原始层与两个低秩矩阵。

## 今天的核心

target_modules 决定改哪些层，r 决定每层的容量，alpha/r 决定标准 LoRA 分支的缩放。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| 原始 Qwen 和 Day 16 的模型加载入口。 | 已注入 LoRA 的模型、目标层结构及可训练参数统计，供 Day 21 复用。 | 否 |

## Qwen 的投影层

Attention 里有 `q_proj`、`k_proj`、`v_proj`、`o_proj`，MLP 里有 `gate_proj`、`up_proj`、`down_proj`。本练习只注入 Q、V，每层各有独立的 A、B。在 24 个 Block 的配置中共替换 48 个投影。覆盖完整 Attention 或同时加入 MLP 会扩大适配容量和训练开销。量化场景也常见选择 `"all-linear"`，具体覆盖仍需检查实际模型。

| 当前配置 | 作用 |
| --- | --- |
| `r=8`、`lora_alpha=16` | rank 8，标准缩放为 2 |
| `lora_dropout=0.05` | 训练时在 LoRA 分支使用 dropout |
| `target_modules=["q_proj", "v_proj"]` | 匹配所有 Block 的 Q、V 投影 |
| `bias="none"` | 保持原偏置冻结 |
| `modules_to_save=None` | 没有额外训练并保存的完整子模块 |
| `fan_in_fan_out=False` | 适配普通 PyTorch Linear 的权重方向 |
| `task_type=TaskType.CAUSAL_LM` | 因果语言模型任务 |

`named_modules()` 遍历模型结构，`get_peft_model` 完成注入。`print_trainable_parameters()` 核对比例后，经 `get_base_model()` 检查第一个 Block 的 Q 投影，确认 W 冻结、默认 Adapter 的 A 和 B 尺寸正确。Q 和 V 的输出维度可能不同，因此用实际权重 shape 计算每层参数数。

对应实现见 [lora_config.py](lora_config.py)。
