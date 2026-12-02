
import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"E:\huggingface\datasets"

from datasets import (
    load_dataset,
    Dataset,
    DatasetDict
)


# ============================================
# 1. 基本配置
# ============================================

DATASET_ID = "yahma/alpaca-cleaned"

NUM_SAMPLES = 1000

SEED = 42


# ============================================
# 2. 加载公开数据集
# ============================================

def load_public_dataset():

    print("\n========== 加载公开数据集 ==========")

    dataset = load_dataset(
        DATASET_ID,
        split=f"train[:{NUM_SAMPLES}]"
    )

    print(dataset)

    return dataset


# ============================================
# 3. 查看数据集信息
# ============================================

def inspect_dataset(dataset):

    print("\n========== 数据集基本信息 ==========")

    print("数据集类型:", type(dataset).__name__)

    print("数据集大小:", dataset.num_rows)

    print("字段名称:", dataset.column_names)

    print("字段类型:", dataset.features)

    print("\n========== 第一条样本 ==========")

    print(dataset[0])

    print("\n========== 前两条样本 ==========")

    print(dataset[:2])

    print("\n========== 第一条样本详细内容 ==========")

    sample = dataset[0]

    print("Instruction:", sample["instruction"])

    print("Input:", sample["input"])

    print("Output:", sample["output"])


# ============================================
# 4. 划分训练集和验证集
# ============================================

def split_dataset(dataset):

    print("\n========== 数据集划分 ==========")

    result = dataset.train_test_split(
        test_size=0.1,
        seed=SEED
    )

    dataset_dict = DatasetDict({
        "train": result["train"],
        "validation": result["test"]
    })

    print(dataset_dict)

    print("训练集大小:", len(dataset_dict["train"]))
    print("验证集大小:", len(dataset_dict["validation"]))

    return dataset_dict


# ============================================
# 5. 手动构造 Dataset
# ============================================

def create_custom_dataset():

    print("\n========== 自定义数据集 ==========")

    data = [
        {
            "instruction": "什么是 Transformer？",
            "input": "",
            "output": "Transformer 是一种基于注意力机制的神经网络架构。"
        },
        {
            "instruction": "什么是 LoRA？",
            "input": "",
            "output": "LoRA 是一种基于低秩分解的参数高效微调方法。"
        },
        {
            "instruction": "什么是 Tokenizer？",
            "input": "",
            "output": "Tokenizer 用于将文本转换为 Token ID。"
        }
    ]

    dataset = Dataset.from_list(data)

    print(dataset)

    print("第一条自定义样本:")

    print(dataset[0])

    return dataset


# ============================================
# 6. 流式读取数据集
# ============================================

def inspect_streaming_dataset():

    print("\n========== Streaming ==========")

    dataset = load_dataset(
        DATASET_ID,
        split="train",
        streaming=True
    )

    print("数据集类型:", type(dataset).__name__)

    for sample in dataset.take(3):

        print("\nInstruction:", sample["instruction"])

        print("Output:", sample["output"])


# ============================================
# 7. 主函数
# ============================================

def main():

    # 加载真实公开数据集
    dataset = load_public_dataset()

    # 查看数据集结构
    inspect_dataset(dataset)

    # 划分训练集和验证集
    dataset_dict = split_dataset(dataset)

    # 手动构造数据集
    create_custom_dataset()

    # 体验流式读取
    inspect_streaming_dataset()


if __name__ == "__main__":
    main()
