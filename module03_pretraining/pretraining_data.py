import os

# ============================================
# 1. 环境配置
# ============================================

os.environ["HF_HOME"] = r"E:\huggingface"

os.environ["HF_DATASETS_CACHE"] = (
    r"E:\huggingface\datasets"
)

import json
from pathlib import Path

import torch

from datasets import (
    load_dataset,
    Dataset,
    DatasetDict,
    load_from_disk
)

from torch.utils.data import DataLoader

# 复用 Day 9
from language_modeling import (
    MODEL_ID,
    load_tokenizer
)

# 复用 Day 8
# Day 9 已经将模块二目录加入搜索路径
from llm_data_pipeline import (
    build_data_collator
)


# ============================================
# 2. 基本配置
# ============================================

DATASET_ID = "Salesforce/wikitext"

DATASET_CONFIG = "wikitext-2-raw-v1"

# 先使用小规模数据完成持续预训练实验
TRAIN_NUM_SAMPLES = 5000

VALIDATION_NUM_SAMPLES = 500

TOKENIZE_BATCH_SIZE = 64

BLOCK_SIZE = 512

BATCH_SIZE = 2

# 保留最后一个不足 BLOCK_SIZE 的分块
KEEP_REMAINDER = True

# 处理后的数据统一保存到 E 盘
OUTPUT_DIR = Path(
    r"E:\llm_training_data\wikitext_qwen"
)

DATASET_PATH = OUTPUT_DIR / "dataset"

METADATA_PATH = OUTPUT_DIR / "metadata.json"

# 3. 加载预训练语料
def load_corpus():

    print("\n========== 加载预训练语料 ==========")

    train_dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=f"train[:{TRAIN_NUM_SAMPLES}]"
    )

    validation_dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=f"validation[:{VALIDATION_NUM_SAMPLES}]"
    )

    dataset = DatasetDict({
        "train": train_dataset,
        "validation": validation_dataset
    })

    print(dataset)

    print("\n第一条训练样本:")

    print(dataset["train"][0])

    return dataset

# 4. 数据清洗
def is_valid_text(sample):
    text=sample["text"]
    #检查类型
    if not isinstance(text,str):
        return False

    #过滤空行
    if not text.strip():
        return False

    # 过滤异常字符
    if "\ufffd" in text:
        return False
    return True

# dataset长这样：
# dataset = DatasetDict({
#     "train":      Dataset({ features: ['text'], num_rows: 1000 }),
#     "validation": Dataset({ features: ['text'], num_rows: 100 }),
#     "test":       Dataset({ features: ['text'], num_rows: 50 }),
# })

def clean_corpus(dataset):
    print("\n========== 清洗预训练语料 ==========")
    cleaned_dataset = dataset.filter(
        is_valid_text
    )
    for split in dataset.keys():
        before = len(dataset[split])
        after = len(cleaned_dataset[split])
        print(
            f"{split}: "
            f"{before} -> {after}"
        )
        if after == 0:
            raise ValueError(
                f"{split} 清洗后没有有效数据"
            )
    return cleaned_dataset

# 5. 生成 Packed 训练样本
# dataset.iter(batch_size=2)
#         │
#         ▼
# batch = {"text": ["我爱吃苹果", "今天天气很好"]}        ← list[str]
#         │ tokenizer(texts)
#         ▼
# encoded = {"input_ids": [[15,23,41,7], [88,12,34,56,78]]}  ← list[list[int]]
#         │ 逐条 extend 进 buffer + 补 EOS
#         ▼
# buffer = [15,23,41,7,2, 88,12,34,56,78,2]             ← 一维 list，11 个
#         │ 算 usable_length = (11//5)*5 = 10，切 0~5, 5~10
#         ▼
# yield 2 个满块
#         │ buffer = buffer[10:] = [2]                  ← 余数留到下轮
#         ▼
# 下一批 "你好" → buffer = [2,5,9,2]，不够一块 → 保留
#         │ 数据读完，keep_remainder=True
#         ▼
# yield 最后余数块 [2,5,9,2]

def generate_packed_samples(
    dataset,
    tokenizer,
    block_size,
    tokenize_batch_size,
    keep_remainder
):
    if block_size < 2:
        raise ValueError("block_size 至少为 2")

    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer 缺少 EOS Token")

    # 跨批次保留剩余 Token
    buffer=[]

    # 分批读取原始数据
    for batch in dataset.iter(batch_size=tokenize_batch_size):
        texts=batch["text"]
        # 预训练不主动截断长文本
        encoded = tokenizer(
            texts,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False
        )

         # 拼接当前批次的所有 Token
        for ids in encoded["input_ids"]:
            if not ids:
                continue
            buffer.extend(ids)
            buffer.append(tokenizer.eos_token_id)

        # 计算能够生成多少个完整 Block
        usable_length = (
            len(buffer) // block_size
        ) * block_size

        # 逐个生成完整训练样本
        for offset in range(0, usable_length, block_size):
            block= buffer[offset:offset+block_size]

            yield{"input_ids": block}

        buffer=buffer[usable_length:]

    # 整个数据集读取结束
    # 处理最后剩余的 Token
    if keep_remainder and len(buffer) >= 2:

        yield {
            "input_ids": buffer
        }

# 6. 构造预训练数据集
def build_pretraining_dataset(dataset, tokenizer):
    print("\n========== 构建 Packed Dataset ==========")

    packed_splits={}
    #分别处理训练集和验证集
    for split, split_dataset in dataset.items():
        print(f"\n正在处理: {split}")
        packed_dataset=Dataset.from_generator(
            generate_packed_samples,
            gen_kwargs={
                "dataset": split_dataset,
                "tokenizer": tokenizer,
                "block_size": BLOCK_SIZE,
                "tokenize_batch_size": (
                    TOKENIZE_BATCH_SIZE
                ),
                "keep_remainder": KEEP_REMAINDER
            }
        )

        packed_splits[split] = packed_dataset

        print(
            "原始文本数量:",
            len(split_dataset)
        )

        print(
            "Packed 样本数量:",
            len(packed_dataset)
        )

        packed_dataset_dict = DatasetDict(
        packed_splits
    )

    print("\n最终预训练数据集:")

    print(packed_dataset_dict)

    return packed_dataset_dict

# 7. 验证预训练数据集
def validate_dataset(
    dataset,
    tokenizer
):

    print("\n========== 验证预训练数据 ==========")

    statistics = {}

    for split, split_dataset in dataset.items():

        if len(split_dataset) == 0:

            raise ValueError(
                f"{split} 没有训练样本"
            )

        total_tokens = 0

        total_targets = 0

        short_blocks = 0

        for index, sample in enumerate(
            split_dataset
        ):

            ids = sample["input_ids"]

            length = len(ids)

            # 检查长度
            if not 2 <= length <= BLOCK_SIZE:

                raise ValueError(
                    f"{split} 样本 {index} 长度异常"
                )

            # 短 Block 只能出现在最后
            if length < BLOCK_SIZE:

                short_blocks += 1

                if index != len(split_dataset) - 1:

                    raise ValueError(
                        "非最后一个 Block 长度不足"
                    )

                if not KEEP_REMAINDER:

                    raise ValueError(
                        "发现不应保留的短 Block"
                    )

            # 检查 Token ID 范围
            if min(ids) < 0 or max(ids) >= len(tokenizer):

                raise ValueError(
                    f"{split} 存在非法 Token ID"
                )

            total_tokens += length

            # 长度为 T 的序列
            # 实际产生 T - 1 个预测目标
            total_targets += length - 1

        statistics[split] = {
            "num_samples": len(split_dataset),
            "total_tokens": total_tokens,
            "total_targets": total_targets,
            "short_blocks": short_blocks
        }

        print(f"\n{split}:")

        print("样本数量:", len(split_dataset))

        print("Token 总量:", total_tokens)

        print("有效预测目标数量:", total_targets)

        print("短 Block 数量:", short_blocks)

        print("数据验证通过")

    return statistics

# 8. 检查训练 Batch


def inspect_training_batch(
    dataset,
    tokenizer
):

    print("\n========== 检查训练 Batch ==========")

    # 复用 Day 8 的 Data Collator
    collator = build_data_collator(
        tokenizer
    )

    train_dataset = dataset["train"]

    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator
    )

    batch = next(iter(loader))

    for name, tensor in batch.items():

        print(
            f"{name} Shape:",
            tensor.shape
        )

    input_ids = batch["input_ids"]

    labels = batch["labels"]

    attention_mask = batch["attention_mask"]

    # 检查有效 Token 的标签
    valid_mask = attention_mask == 1

    if not torch.equal(
        input_ids[valid_mask],
        labels[valid_mask]
    ):

        raise ValueError(
            "有效位置 Labels 与 Input IDs 不一致"
        )

    # 检查 Padding 对应的 Loss Mask
    padding_mask = attention_mask == 0

    if not torch.all(
        labels[padding_mask] == -100
    ).item():

        raise ValueError(
            "Padding Labels 设置错误"
        )

    print("\n第一条样本前 20 个 Token:")

    print(input_ids[0, :20])

    print("\n第一条样本对应的 Labels:")

    print(labels[0, :20])

    print("\n第一条样本解码结果:")

    print(
        tokenizer.decode(
            input_ids[0][valid_mask[0]].tolist(),
            skip_special_tokens=False
        )
    )

    print("\n训练 Batch 检查通过")


# ============================================
# 9. 保存数据与实验配置
# ============================================

def save_processed_dataset(
    dataset,
    tokenizer,
    statistics
):

    print("\n========== 保存预训练数据 ==========")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 保存 DatasetDict
    dataset.save_to_disk(
        str(DATASET_PATH)
    )

    # 保存数据处理配置
    metadata = {
        "dataset_id": DATASET_ID,
        "dataset_config": DATASET_CONFIG,
        "model_id": MODEL_ID,
        "tokenizer_size": len(tokenizer),
        "eos_token_id": tokenizer.eos_token_id,
        "train_num_samples": TRAIN_NUM_SAMPLES,
        "validation_num_samples": (
            VALIDATION_NUM_SAMPLES
        ),
        "block_size": BLOCK_SIZE,
        "tokenize_batch_size": TOKENIZE_BATCH_SIZE,
        "keep_remainder": KEEP_REMAINDER,
        "statistics": statistics
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("数据保存位置:", DATASET_PATH)

    print("配置保存位置:", METADATA_PATH)

    # 重新加载，确认保存的数据可用
    restored_dataset = load_from_disk(
        str(DATASET_PATH)
    )

    for split in dataset.keys():

        if len(restored_dataset[split]) != len(dataset[split]):

            raise RuntimeError(
                f"{split} 保存前后样本数量不一致"
            )

    print("\n数据保存及重新加载验证通过")


# ============================================
# 10. 主函数
# ============================================

def main():

    # 1. 加载原始预训练语料
    dataset = load_corpus()

    # 2. 加载已有的 Qwen Tokenizer
    tokenizer = load_tokenizer()

    # 3. 清洗语料
    dataset = clean_corpus(
        dataset
    )

    # 4. Tokenization + Packing + Chunking
    packed_dataset = build_pretraining_dataset(
        dataset,
        tokenizer
    )

    # 5. 验证数据集
    statistics = validate_dataset(
        packed_dataset,
        tokenizer
    )

    # 6. 验证训练 Batch
    inspect_training_batch(
        packed_dataset,
        tokenizer
    )

    # 7. 持久化保存
    save_processed_dataset(
        packed_dataset,
        tokenizer,
        statistics
    )


if __name__ == "__main__":

    main()
