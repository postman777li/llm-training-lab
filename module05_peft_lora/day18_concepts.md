# Day 18 PEFT 参数高效微调

## 今天在干什么

加载缓存的 Qwen，分别统计全参数微调和注入 LoRA 后的参数量与估算内存。

## 今天的核心

PEFT 冻结大部分预训练参数，通过少量可训练参数适配任务。SFT 描述训练目标，PEFT 描述参数更新方式，LoRA 是一种 PEFT 方法。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| 原始 Qwen2.5-0.5B-Instruct 权重。 | 全量、冻结、可训练参数数目，以及 FP32 + AdamW 的参数相关开销估算。 | 否 |

## 对照代码理解

`report_parameters` 通过 `p.numel()` 统计元素个数，使用 `p.requires_grad` 判断参数是否参与求导。先对同一模型做全参数对照，再用 `get_peft_model` 注入 LoRA，避免重复加载巨大模型。注入会修改目标层，注入之后不能再把原引用当作干净的基线。

总参数数为 $P$、可训练数为 $P_t$ 时，脚本近似估算权重 $4P$ 字节、梯度 $4P_t$ 字节和 AdamW 一阶／二阶状态 $8P_t$ 字节。模型权重仍需加载，激活和工作区等没有计入。因此输出是参数相关开销的估算，实际峰值在 Day 21 测量。

PEFT 还包括插入小模块的 Adapter、学习连续输入嵌入的 Prompt Tuning，以及为注意力引入可训练前缀的 Prefix Tuning。这里用 LoRA 调整 Q、V 投影的有效权重。安装依赖时，`python -m pip install -r requirements.txt` 要使用实际运行脚本的 Python 环境。聊天中的 `No module named 'peft'` 就是该环境缺少依赖。

对应实现见 [peft_basics.py](peft_basics.py)。
