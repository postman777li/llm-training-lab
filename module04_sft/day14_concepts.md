# Day 14 Chat Template 与回答边界

## 今天在干什么

把 Day 13 的问答字符串转为 Qwen 的对话格式和 Token ID，定位回答从哪个位置开始。

## 今天的核心

同一模板分别编码待回答的 Prompt 和完整对话，校验 Token 前缀，再用 prompt_length 标记切分点。

## 输入与产出

| 输入 | 产出 | 更新参数 |
| --- | --- | --- |
| Day 13 保存的 `prompt`、`completion` 数据及配套 Tokenizer。 | 带有 `messages`、`text`、`input_ids`、`prompt_length`、`token_length` 的 Chat Dataset。 | 否 |

## 对照代码理解

`format_chat_sample` 先构造只有 user 的消息列表，再追加 assistant 回答得到完整列表。模板可以包含 system、user、assistant 及轮次结束标记。角色标记和换行是模型输入的一部分，换模型时应使用其原生模板。下面省略模板可能插入的 system 消息。

```text
<|im_start|>user
将英文翻译成中文

Hello<|im_end|>
<|im_start|>assistant
你好<|im_end|>
```

对 user 列表用 `add_generation_prompt=True`，保留助手开头。对完整对话用 `False`，它已有回答。示意 Prompt IDs 为 `[11, 12, 13, 14]`，完整 IDs 为 `[11, 12, 13, 14, 21, 22]`，因此 `prompt_length=4`，监督区间从索引 4 开始。字符长度不能替代 Token 数，文本看起来是前缀也需要检查 `input_ids[:prompt_length] == prompt_ids`。

两步编码时，`apply_chat_template(..., tokenize=False)` 渲染字符串，再用 `tokenizer(..., add_special_tokens=False)["input_ids"]`。模板已经放入特殊标记，关闭额外插入可避免重复。普通 `tokenizer(...)` 返回类字典编码对象，`["input_ids"]` 取出 ID 字段。如果把已经编码的对象再次传给 tokenizer，会发生输入类型错误。也可用 `apply_chat_template(..., tokenize=True, return_dict=False)` 直接取 ID 列表，并保留单独渲染的完整文本用于检查。

`build_chat_dataset` 通过 `map` 和 `fn_kwargs` 传入 Tokenizer，分别处理两个 split。长度条件为 `prompt_length < token_length <= 512`，剔除无监督区间或超长的样本。首条样本可解码 `input_ids[prompt_length:]` 检查回答与结束标记。处理结果保存在 `E:\llm_training_data\alpaca_sft\chat_dataset`。

对应实现见 [chat_template.py](chat_template.py)。
