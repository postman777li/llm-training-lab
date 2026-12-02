
import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"E:\huggingface\datasets"

import json
import hashlib

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

# 复用 Day 5
from load_datasets import (
    load_public_dataset,
    SEED
)

# 复用 Day 6
from dataset_processing import (
    is_valid,
    format_sample
)


# ============================================
# 1. 基本配置
# ============================================

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

MIN_TOKENS = 8
MAX_TOKENS = 512


# ============================================
# 2. 过滤脏数据
# ============================================

def is_clean_sample(sample):

    # 复用 Day 6 的空值检查
    if not is_valid(sample):
        return False

    for field in ["instruction", "input", "output"]:

        text = sample[field] or ""

        # 检查 Unicode 替换字符
        if "\ufffd" in text:
            return False

    return True


def filter_dirty_data(dataset):

    print("\n========== 脏数据过滤 ==========")

    before = len(dataset)

    dataset = dataset.filter(is_clean_sample)

    print("过滤前:", before)
    print("过滤后:", len(dataset))
    print("删除数量:", before - len(dataset))

    return dataset


# ============================================
# 3. 生成数据指纹
# ============================================

def make_hash(fields):

    # 去除每个字段首尾空白字符
    normalized = [
        (field or "").strip()
        for field in fields
    ]

    # 将多个字段转换成一个字符串
    text = json.dumps(
        normalized,
        ensure_ascii=False
    )

    # 生成 SHA-256 指纹
    key = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    return key


def add_sample_keys(sample):

    # 问题指纹
    prompt_key = make_hash([
        sample["instruction"],
        sample["input"]
    ])

    # 完整样本指纹
    sample_key = make_hash([
        sample["instruction"],
        sample["input"],
        sample["output"]
    ])

    return {
        "prompt_key": prompt_key,
        "sample_key": sample_key
    }


# ============================================
# 4. 数据去重
# ============================================

def deduplicate_dataset(dataset):

    print("\n========== 数据去重 ==========")

    before = len(dataset)

    # 为所有样本添加指纹
    dataset = dataset.map(add_sample_keys)

    seen = set()

    keep_indices = []

    for index, key in enumerate(dataset["sample_key"]):

        # 如果这条数据之前没有出现过
        if key not in seen:

            seen.add(key)

            keep_indices.append(index)

    # 只保留第一次出现的样本
    dataset = dataset.select(keep_indices)

    print("去重前:", before)
    print("去重后:", len(dataset))
    print("重复样本数量:", before - len(dataset))

    return dataset


# ============================================
# 5. 加载 Tokenizer
# ============================================

def load_tokenizer():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    return tokenizer


# ============================================
# 6. 统计 Token 长度
# ============================================

def add_token_lengths(dataset, tokenizer):

    print("\n========== Token 长度统计 ==========")

    # 复用 Day 6 的文本格式转换函数
    dataset = dataset.map(format_sample)

    def tokenize_batch(batch):

        encoded = tokenizer(
            batch["text"],
            add_special_tokens=False,
            padding=False,
            truncation=False
        )

        lengths = []

        for ids in encoded["input_ids"]:

            lengths.append(len(ids))

        return {
            "token_length": lengths
        }

    dataset = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=100
    )

    lengths = dataset["token_length"]

    if len(lengths) > 0:

        print("最短 Token 长度:", min(lengths))
        print("最长 Token 长度:", max(lengths))
        print("平均 Token 长度:", sum(lengths) / len(lengths))

    return dataset


# ============================================
# 7. Token 长度过滤
# ============================================

def is_valid_length(sample):

    length = sample["token_length"]

    return MIN_TOKENS <= length <= MAX_TOKENS


def filter_by_length(dataset):

    print("\n========== 长度过滤 ==========")

    before = len(dataset)

    dataset = dataset.filter(is_valid_length)

    print("过滤前:", before)
    print("过滤后:", len(dataset))
    print("删除数量:", before - len(dataset))

    return dataset


# ============================================
# 8. 完整数据清洗流程
# ============================================

def clean_dataset(dataset, tokenizer):

    original_size = len(dataset)

    # 过滤脏数据
    dataset = filter_dirty_data(dataset)

    # 去重
    dataset = deduplicate_dataset(dataset)

    # 统计 Token 长度
    dataset = add_token_lengths(
        dataset,
        tokenizer
    )

    # 过滤过长或过短的数据
    dataset = filter_by_length(dataset)

    print("\n========== 清洗结果 ==========")

    print("原始样本数量:", original_size)
    print("最终样本数量:", len(dataset))

    if original_size > 0:

        retention_rate = len(dataset) / original_size

        print(f"数据保留率: {retention_rate:.2%}")

    return dataset


# ============================================
# 9. 按问题分组划分数据集
# ============================================

def split_clean_dataset(dataset):

    print("\n========== 按问题划分数据集 ==========")

    # 获取所有不重复的问题指纹
    unique_keys = sorted(
        set(dataset["prompt_key"])
    )

    if len(unique_keys) < 2:
        raise ValueError("至少需要两个不同的问题")

    # 将问题指纹构造成 Dataset
    key_dataset = Dataset.from_dict({
        "prompt_key": unique_keys
    })

    # 对问题组进行划分，而不是直接划分样本
    result = key_dataset.train_test_split(
        test_size=0.1,
        seed=SEED
    )

    train_keys = set(
        result["train"]["prompt_key"]
    )

    validation_keys = set(
        result["test"]["prompt_key"]
    )

    train_indices = []
    validation_indices = []

    # 根据问题指纹决定样本属于哪个集合
    for index, key in enumerate(dataset["prompt_key"]):

        if key in train_keys:

            train_indices.append(index)

        else:

            validation_indices.append(index)

    dataset_dict = DatasetDict({
        "train": dataset.select(train_indices),
        "validation": dataset.select(validation_indices)
    })

    print("训练集样本数量:", len(dataset_dict["train"]))
    print("验证集样本数量:", len(dataset_dict["validation"]))

    return dataset_dict


# ============================================
# 10. 检查数据泄漏
# ============================================

def check_data_leakage(dataset_dict):

    print("\n========== 数据泄漏检查 ==========")

    train_keys = set(
        dataset_dict["train"]["prompt_key"]
    )

    validation_keys = set(
        dataset_dict["validation"]["prompt_key"]
    )

    # 获取两个集合中重复的问题
    overlap = train_keys & validation_keys

    print("重复问题数量:", len(overlap))

    if len(overlap) == 0:

        print("未发现相同问题跨集合重复")

    else:

        print("警告：存在重复问题")


# ============================================
# 11. 主函数
# ============================================

def main():

    # 加载 Day 5 的数据集
    dataset = load_public_dataset()

    # 加载模块一的 Tokenizer
    tokenizer = load_tokenizer()

    # 执行完整数据清洗流程
    dataset = clean_dataset(
        dataset,
        tokenizer
    )

    # 划分训练集与验证集
    dataset_dict = split_clean_dataset(dataset)

    # 检查是否存在重复问题
    check_data_leakage(dataset_dict)

    print("\n========== 最终数据集 ==========")

    print(dataset_dict)

    print("\n第一条训练样本:")

    print(dataset_dict["train"][0])
# {
#     "instruction": "什么是AI？",
#     "input": "",
#     "output": "人工智能是一种技术。",
#     "text": "Instruction: 什么是AI？\nResponse: 人工智能是一种技术。",
#     "prompt_key": "...",
#     "sample_key": "...",
#     "token_length": 20
# }

if __name__ == "__main__":
    main()
