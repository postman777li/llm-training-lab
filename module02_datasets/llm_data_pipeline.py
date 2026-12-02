
import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"E:\huggingface\datasets"

import torch

from datasets import Dataset
from torch.utils.data import DataLoader

# 复用 Day 5
from load_datasets import (
    load_public_dataset,
    SEED
)

# 复用 Day 7
from data_cleaning import (
    load_tokenizer,
    clean_dataset,
    split_clean_dataset,
    check_data_leakage
)


# ============================================
# 1. 基本配置
# ============================================

MAX_LENGTH = 512

BATCH_SIZE = 4

BLOCK_SIZE = 512


# ============================================
# 2. 配置 Tokenizer
# ============================================

def configure_tokenizer(tokenizer):

    # 如果没有 PAD Token，则使用 EOS Token
    if tokenizer.pad_token is None:

        tokenizer.pad_token = tokenizer.eos_token

    # 训练阶段使用右侧 Padding
    tokenizer.padding_side = "right"

    print("\n========== Tokenizer 配置 ==========")

    print("PAD Token:", tokenizer.pad_token)
    print("PAD Token ID:", tokenizer.pad_token_id)

    print("EOS Token:", tokenizer.eos_token)
    print("EOS Token ID:", tokenizer.eos_token_id)

    return tokenizer


# ============================================
# 3. Tokenization
# ============================================

def tokenize_dataset(dataset_dict, tokenizer):

    print("\n========== Tokenization ==========")

    def tokenize_batch(batch):

        # 预留一个位置给 EOS
        encoded = tokenizer(
            batch["text"],
            add_special_tokens=False,
            padding=False,
            truncation=True,
            max_length=MAX_LENGTH - 1
        )

        input_ids = []

        for ids in encoded["input_ids"]:

            # 在每条样本末尾添加 EOS
            ids = ids + [tokenizer.eos_token_id]

            input_ids.append(ids)

        return {
            "input_ids": input_ids
        }

    tokenized_dataset = dataset_dict.map(
        tokenize_batch,
        batched=True,
        batch_size=100,
        remove_columns=dataset_dict["train"].column_names
    )

    print(tokenized_dataset)

    print("\n第一条编码后的训练样本:")

    print(tokenized_dataset["train"][0])

    return tokenized_dataset


# ============================================
# 4. 手动构造 Data Collator
# ============================================

def build_data_collator(tokenizer):
#     features = [
#     {"input_ids": [11, 12, 13]},
#     {"input_ids": [21, 22, 23, 24, 25]}
# ]
    def collate_fn(features):

        # 动态 Padding，并转换为 Tensor
        batch = tokenizer.pad(
            features,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        # 复制 input_ids 作为 Labels
        labels = batch["input_ids"].clone()

        # Padding 位置不参与 Loss
        labels[batch["attention_mask"] == 0] = -100

        batch["labels"] = labels

        return batch

    return collate_fn


# ============================================
# 5. 构造 DataLoader
# ============================================

def build_dataloaders(tokenized_dataset, tokenizer):

    data_collator = build_data_collator(tokenizer)

    # 固定训练集 Shuffle 的随机种子
    generator = torch.Generator()

    generator.manual_seed(SEED)

    train_loader = DataLoader(
        tokenized_dataset["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=data_collator,
        generator=generator
    )

    validation_loader = DataLoader(
        tokenized_dataset["validation"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=data_collator
    )

    return train_loader, validation_loader


# ============================================
# 6. 查看 Batch
# ============================================

def inspect_batch(loader):

    print("\n========== Batch 信息 ==========")

    batch = next(iter(loader))

    print("Input IDs:")

    print(batch["input_ids"])

    print("\nAttention Mask:")

    print(batch["attention_mask"])

    print("\nLabels:")

    print(batch["labels"])

    print("\n========== Tensor Shape ==========")

    for name, tensor in batch.items():

        print(name, tensor.shape)

    return batch


# ============================================
# 7. 计算 Token 利用率
# ============================================

def inspect_token_utilization(loader):

    total_positions = 0

    valid_tokens = 0

    for batch in loader:

        attention_mask = batch["attention_mask"]

        # Tensor 中所有元素的数量
        total_positions += attention_mask.numel()

        # Attention Mask 中 1 的数量
        valid_tokens += attention_mask.sum().item()

    padding_tokens = total_positions - valid_tokens

    utilization = valid_tokens / total_positions

    print("\n========== Token 利用率 ==========")

    print("总 Token 位置:", total_positions)

    print("有效 Token 数量:", valid_tokens)

    print("Padding 数量:", padding_tokens)

    print(f"Token 利用率: {utilization:.2%}")

    return utilization


# ============================================
# 8. 基础 Sequence Packing
# ============================================

def pack_dataset(dataset):

    print("\n========== Sequence Packing ==========")

    all_ids = []

    # 将所有 Token 序列拼接起来
    # 每条序列已经包含 EOS
    for ids in dataset["input_ids"]:

        all_ids.extend(ids)

    packed_sequences = []

    # 按照 BLOCK_SIZE 进行切分
    for start in range(0, len(all_ids), BLOCK_SIZE):

        block = all_ids[start:start + BLOCK_SIZE]

        if len(block) > 0:

            packed_sequences.append(block)

    # 构造新的 Dataset
    packed_dataset = Dataset.from_dict({
        "input_ids": packed_sequences
    })

    print("Packing 前样本数量:", len(dataset))

    print("Packing 后序列数量:", len(packed_dataset))

    print("有效 Token 总数量:", len(all_ids))

    return packed_dataset


# ============================================
# 9. 比较 Packing 前后利用率
# ============================================

def compare_packing(tokenized_dataset, tokenizer):

    data_collator = build_data_collator(tokenizer)

    train_dataset = tokenized_dataset["train"]

    # Packing 前
    normal_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=data_collator
    )

    print("\n========== Packing 前 ==========")

    normal_utilization = inspect_token_utilization(
        normal_loader
    )

    # Packing 只在训练集内部进行
    packed_dataset = pack_dataset(train_dataset)

    packed_loader = DataLoader(
        packed_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=data_collator
    )

    print("\n========== Packing 后 ==========")

    packed_utilization = inspect_token_utilization(
        packed_loader
    )

    improvement = packed_utilization - normal_utilization

    print("\n========== Packing 效率对比 ==========")

    print(f"Packing 前: {normal_utilization:.2%}")

    print(f"Packing 后: {packed_utilization:.2%}")

    print(f"提升: {improvement * 100:.2f} 个百分点")


# ============================================
# 10. 主函数
# ============================================

def main():

    # Day 5：加载原始数据集
    dataset = load_public_dataset()

    # 加载模块一的 Tokenizer
    tokenizer = load_tokenizer()

    tokenizer = configure_tokenizer(tokenizer)

    # Day 7：数据清洗
    dataset = clean_dataset(
        dataset,
        tokenizer
    )

    # Day 7：按问题划分数据集
    dataset_dict = split_clean_dataset(dataset)

    # Day 7：检查数据泄漏
    check_data_leakage(dataset_dict)

    # Day 8：Tokenization
    tokenized_dataset = tokenize_dataset(
        dataset_dict,
        tokenizer
    )

    # 构造训练集和验证集 DataLoader
    train_loader, validation_loader = build_dataloaders(
        tokenized_dataset,
        tokenizer
    )

    # 查看训练 Batch
    print("\n========== 训练集 Batch ==========")

    inspect_batch(train_loader)

    # 查看验证 Batch
    print("\n========== 验证集 Batch ==========")

    inspect_batch(validation_loader)

    # 比较 Packing 前后的 Token 利用率
    compare_packing(
        tokenized_dataset,
        tokenizer
    )


if __name__ == "__main__":
    main()

