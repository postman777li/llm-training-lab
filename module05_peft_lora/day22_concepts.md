# Day 22 LoRA 保存、加载与合并

## 今天在干什么

加载基础模型与 Day 21 Adapter，对比开关 Adapter 时的生成，再验证合并并保存完整模型。

## 今天的核心

可单独管理 Adapter，也可把增量折叠进基础权重。合并后的模型可以直接加载，功能等价用固定输入和数值容差验证。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| Day 21 的 final_adapter（含配置、权重和 Tokenizer）与对应的基础模型缓存。 | 基线和 LoRA 的生成示例、合并前后 logits 一致性检查，以及 merged_model。 | 否，合并是矩阵计算 |

## 两种部署方式

独立 Adapter 由 `PeftConfig.from_pretrained` 读取基础模型标识等配置，再用 `PeftModel.from_pretrained(..., is_trainable=False)` 加载到匹配的基础模型。适合共享基础权重；同一模型可以用 `load_adapter` 注册额外 Adapter，再用 `set_adapter` 切换。当前脚本只加载一个 Adapter，用 `with model.disable_adapter():` 临时获得原模型生成结果，退出上下文后恢复该 Adapter。

合并用 $W_{merged}=W+(\alpha/r)BA$，把独立的 LoRA 分支写入普通线性层。举例，$W$ 是 $2\times2$ 单位矩阵，A 为 $[1,2]$，B 为 $[3,4]^T$，缩放为 1，则 $W_{merged}$ 的两行分别为 $[4,6]$ 和 $[4,9]$。合并后无需单独加载 Adapter，磁盘上则是完整模型大小，且这份合并模型不能用 `set_adapter` 切换已折叠的增量。

`merge_and_unload(safe_merge=True)` 后，以相同模板、相同输入、eval 模式比较最后一个位置的词表 logits，容差为 `atol=1e-3, rtol=1e-4`。浮点误差允许小差异。检查仅覆盖当前固定样本的一致性，生成打开 Adapter 前后的差异属于定性观察。

通过检查后，脚本保存模型和 Tokenizer 到 `E:\llm_training_outputs\qwen_lora\merged_model`。该目录可以直接交给 `AutoModelForCausalLM.from_pretrained`。比较合并前后应先存好独立分支结果，因为合并会卸载 Adapter 包装。

对应实现见 [lora_inference.py](lora_inference.py)。
