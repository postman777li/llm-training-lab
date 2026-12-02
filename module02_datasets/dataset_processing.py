
import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"E:\huggingface\datasets"

# 复用 Day 5 的数据加载函数和随机种子
from load_datasets import (
    load_public_dataset,
    SEED
)


# ============================================
# 1. 过滤无效样本
# ============================================

def is_valid(sample):
    instruction = (sample["instruction"] or "").strip()
    output = (sample["output"] or "").strip()
    # 指令和回答都不能为空
    return len(instruction) > 0 and len(output) > 0
def filter_dataset(dataset):

    print("\n========== 数据过滤 ==========")

    print("过滤前样本数量:", len(dataset))

    dataset = dataset.filter(is_valid)
    print("过滤后样本数量:", len(dataset))
    return dataset


# ============================================
# 2. 将原始数据转换为统一文本格式
# ============================================

def format_sample(sample):

    instruction = (sample["instruction"] or "").strip()
    input_text = (sample["input"] or "").strip()
    output = (sample["output"] or "").strip()
    if input_text:
        text = (
            f"Instruction: {instruction}\n"
            f"Input: {input_text}\n"
            f"Response: {output}"
        )
    else:
        text = (
            f"Instruction: {instruction}\n"
            f"Response: {output}"
        )
    return {
        "text": text
    }


def format_dataset(dataset):

    print("\n========== Map 数据转换 ==========")

    dataset = dataset.map(format_sample)

    print("转换后的字段:", dataset.column_names)

    print("第一条转换后的文本:")

    print(dataset[0]["text"])

    return dataset


# ============================================
# 3. 批量统计文本长度
# ============================================

def calculate_lengths(batch):

    texts = batch["text"]

    lengths = []

    for text in texts:

        lengths.append(len(text))

    return {
        "length": lengths
    }


def add_length_column(dataset):

    print("\n========== Batched Map ==========")

    dataset = dataset.map(
        calculate_lengths,
        batched=True,
        batch_size=100
    )

    print("新增长度字段:", dataset.column_names)

    print("前5条文本的字符长度:")

    print(dataset[:5]["length"])

    return dataset


# ============================================
# 4. 删除不再需要的字段
# ============================================

def remove_unused_columns(dataset):

    print("\n========== 删除字段 ==========")

    dataset = dataset.remove_columns([
        "instruction",
        "input",
        "output"
    ])

    print("剩余字段:", dataset.column_names)

    return dataset


# ============================================
# 5. 打乱数据并选择部分样本
# ============================================

def shuffle_and_select(dataset):

    print("\n========== Shuffle and Select ==========")

    dataset = dataset.shuffle(seed=SEED)

    # 防止样本数量不足100条
    num_samples = min(100, len(dataset))

    dataset = dataset.select(
        range(num_samples)
    )

    print("最终样本数量:", len(dataset))

    return dataset


# ============================================
# 6. 完整的数据预处理流程
# ============================================

def process_dataset(dataset):

    # 过滤无效数据
    dataset = filter_dataset(dataset)

    # 将原始字段拼接成统一文本
    dataset = format_dataset(dataset)

    # 批量计算文本长度
    dataset = add_length_column(dataset)

    # 删除原始字段
    dataset = remove_unused_columns(dataset)

    # 打乱并抽取部分样本
    dataset = shuffle_and_select(dataset)

    return dataset


# ============================================
# 7. 主函数
# ============================================

def main():

    # 复用 Day 5 的代码
    dataset = load_public_dataset()

    # 执行完整数据预处理流程
    processed_dataset = process_dataset(dataset)

    print("\n========== 最终数据集 ==========")

    print(processed_dataset)

    if len(processed_dataset) > 0:

        sample = processed_dataset[0]

        print("\n第一条处理后的样本:")

        print("Text:")

        print(sample["text"])

        print("Length:", sample["length"])


if __name__ == "__main__":
    main()
