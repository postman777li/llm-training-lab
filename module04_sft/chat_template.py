from sft_data_basics import (
    OUTPUT_DIR,
    DATASET_PATH,
    load_tokenizer
)

from datasets import DatasetDict, load_from_disk


# ============================================
# 1. 基本配置
# ============================================

MAX_LENGTH = 512

CHAT_DATASET_PATH = OUTPUT_DIR / "chat_dataset"


# ============================================
# 2. 转换单条对话样本
# ============================================
def format_chat_sample(sample, tokenizer):
    # 构造用户消息
    prompt_messages = [
        {
            "role": "user",
            "content": sample["prompt"]
        }
    ]
    # 构造完整对话
    full_messages = prompt_messages + [
        {
            "role": "assistant",
            "content": sample["completion"]
        }
    ]
    # 生成回答之前的文本
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )
    # 生成完整训练文本
    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False
    )

    # 分别进行 Tokenization
    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False
    )["input_ids"]

    input_ids = tokenizer(
        full_text,
        add_special_tokens=False
    )["input_ids"]

    prompt_length = len(prompt_ids)

    # 检查 Prompt 是否为完整序列的前缀
    if input_ids[:prompt_length] != prompt_ids:
        raise ValueError("Prompt Token 边界不一致")

    return {
        "messages": full_messages,
        "text": full_text,
        "input_ids": input_ids,
        "prompt_length": prompt_length,
        "token_length": len(input_ids)
    }


# ============================================
# 3. 构建完整 Chat Dataset
# ============================================

def build_chat_dataset(dataset_dict, tokenizer):

    chat_splits = {}

    for split, dataset in dataset_dict.items():

        chat_dataset = dataset.map(
            format_chat_sample,
            fn_kwargs={"tokenizer": tokenizer},
            remove_columns=dataset.column_names
        )

        # 过滤超长样本与没有监督目标的样本
        chat_dataset = chat_dataset.filter(
            lambda sample:
                sample["prompt_length"]
                < sample["token_length"]
                <= MAX_LENGTH
        )

        if len(chat_dataset) == 0:
            raise ValueError(f"{split} 数据集为空")

        chat_splits[split] = chat_dataset

        print(
            f"{split}: "
            f"{len(dataset)} -> {len(chat_dataset)}"
        )

    return DatasetDict(chat_splits)


# ============================================
# 4. 主函数
# ============================================

def main():

    # 加载 Day 13 保存的数据
    dataset = load_from_disk(str(DATASET_PATH))

    # 复用已有 Tokenizer
    tokenizer = load_tokenizer()

    # 构建对话数据集
    chat_dataset = build_chat_dataset(
        dataset,
        tokenizer
    )

    print(chat_dataset)

    # 检查第一条训练样本
    sample = chat_dataset["train"][0]

    print("\n========== Messages ==========")
    print(sample["messages"])

    print("\n========== Full Text ==========")
    print(sample["text"])

    print("\n========== Token IDs ==========")
    print(sample["input_ids"])

    print("\nPrompt 长度:", sample["prompt_length"])
    print("完整序列长度:", sample["token_length"])

    # 检查真正的监督目标
    completion_ids = sample["input_ids"][
        sample["prompt_length"]:
    ]

    print("\n========== Completion ==========")

    print(tokenizer.decode(
        completion_ids,
        skip_special_tokens=False
    ))

    # 持久化保存
    chat_dataset.save_to_disk(
        str(CHAT_DATASET_PATH)
    )

    print("\n数据保存位置:", CHAT_DATASET_PATH)


if __name__ == "__main__":
    main()