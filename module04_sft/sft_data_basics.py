import os
import sys
import json
from pathlib import Path

# ============================================
# 1. 环境与路径配置
# ============================================

os.environ["HF_HOME"] = r"E:\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"E:\huggingface\datasets"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODULE02_DIR = PROJECT_ROOT / "module02_datasets"

sys.path.insert(0, str(MODULE02_DIR))

from datasets import DatasetDict

# 复用 Day 5
from load_datasets import (
    DATASET_ID,
    NUM_SAMPLES,
    SEED,
    load_public_dataset
)

# 复用 Day 7
from data_cleaning import (
    MODEL_ID,
    load_tokenizer,
    clean_dataset,
    split_clean_dataset,
    check_data_leakage
)


# ============================================
# 2. 数据保存路径
# ============================================

OUTPUT_DIR = Path(r"E:\llm_training_data\alpaca_sft")

DATASET_PATH = OUTPUT_DIR / "dataset"

METADATA_PATH = OUTPUT_DIR / "metadata.json"



# 3. 转换单条 SFT 样本
def format_sft_sample(sample):
    instruction=sample["instruction"].strip()
    input_text=(sample["input"] or "").strip()
    output=sample["output"].strip()

    # 将 Instruction 和 Input 合并为 Prompt
    if input_text:
        prompt= f"{instruction}\n\n{input_text}"
    else:
        prompt=instruction

    return {
        "prompt":prompt,
        "completion":output
    }

# 4. 构建 SFT 数据集
def build_sft_dataset(dataset_dict):
    print("\n========== 构建 SFT 数据集 ==========")
    sft_splits={}

    for split,dataset in dataset_dict.items():
        sft_dataset=dataset.map(
            format_sft_sample,
            remove_columns=dataset.column_names
        )

        if(len(sft_dataset)) == 0:
            raise ValueError(f"{split} 数据集为空")

        sft_splits[split] = sft_dataset

    sft_dataset_dict=DatasetDict(sft_splits)

    print(sft_dataset_dict)
    print("\n第一条训练样本:")
    sample = sft_dataset_dict["train"][0]
    print("Prompt:")
    print(sample["prompt"])
    print("\nCompletion:")
    print(sample["completion"])
    return sft_dataset_dict

# 5. 保存数据集与配置
def save_sft_dataset(dataset_dict):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )
    dataset_dict.save_to_disk(
        str(DATASET_PATH)
    )
    metadata = {
        "dataset_id": DATASET_ID,
        "model_id": MODEL_ID,
        "num_raw_samples": NUM_SAMPLES,
        "seed": SEED,
        "data_format": "prompt_completion",
        "statistics": {
            split: len(dataset)
            for split, dataset in dataset_dict.items()
        }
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
    print("\n========== 保存完成 ==========")
    print("数据集保存位置:", DATASET_PATH)
    print("配置保存位置:", METADATA_PATH)


def main():

    # Day 5：加载原始指令数据
    dataset = load_public_dataset()

    # Day 7：加载 Tokenizer
    tokenizer = load_tokenizer()

    # Day 7：过滤、去重、长度检查
    dataset = clean_dataset(
        dataset,
        tokenizer
    )

    # Day 7：按照问题指纹划分数据集
    dataset_dict = split_clean_dataset(dataset)

    # Day 7：检查数据泄漏
    check_data_leakage(dataset_dict)

    # 发现相同问题跨集合重复时终止处理
    train_keys = set(
        dataset_dict["train"]["prompt_key"]
    )

    validation_keys = set(
        dataset_dict["validation"]["prompt_key"]
    )

    if train_keys & validation_keys:
        raise ValueError("发现数据泄漏")

    # Day 13：转换为 SFT 数据格式
    sft_dataset = build_sft_dataset(dataset_dict)

    # Day 13：保存处理后的数据
    save_sft_dataset(sft_dataset)


if __name__ == "__main__":
    main()