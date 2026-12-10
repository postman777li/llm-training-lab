import torch

from datasets import load_from_disk
from torch.utils.data import DataLoader

# 复用 Day 13
from sft_data_basics import SEED, load_tokenizer

# 复用 Day 14
from chat_template import CHAT_DATASET_PATH


BATCH_SIZE = 2


# ============================================
# 1. 构建 SFT Data Collator
# ============================================

def build_sft_collator(tokenizer):

    tokenizer.padding_side = "right"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def collate_fn(features):

        # 只提取模型需要的 input_ids
        inputs = [
            {"input_ids": feature["input_ids"]}
            for feature in features
        ]

        # 动态 Padding
        batch = tokenizer.pad(
            inputs,
            padding=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        # 复制 input_ids 作为 Labels
        labels = batch["input_ids"].clone()

        # 屏蔽每条样本的 Prompt
        for i, feature in enumerate(features):

            prompt_length = feature["prompt_length"]

            if not 0 < prompt_length < len(feature["input_ids"]):
                raise ValueError("Prompt 长度异常")

            labels[i, :prompt_length] = -100

        # 屏蔽 Padding
        labels[batch["attention_mask"] == 0] = -100

        batch["labels"] = labels

        return batch

    return collate_fn


# ============================================
# 2. 构建 DataLoader
# ============================================

def build_dataloaders(dataset, tokenizer):

    collator = build_sft_collator(tokenizer)

    generator = torch.Generator().manual_seed(SEED)

    train_loader = DataLoader(
        dataset["train"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collator,
        generator=generator
    )

    validation_loader = DataLoader(
        dataset["validation"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collator
    )

    return train_loader, validation_loader


# ============================================
# 3. 检查训练 Batch
# ============================================

def inspect_batch(loader, tokenizer):

    batch = next(iter(loader))

    for name, tensor in batch.items():
        print(f"\n{name} Shape:", tensor.shape)
        print(tensor)

    for i, labels in enumerate(batch["labels"]):

        # 提取参与 Loss 的 Token
        target_ids = labels[labels != -100]

        if target_ids.numel() == 0:
            raise ValueError("样本没有有效监督目标")

        print(f"\n========== 样本 {i} ==========")

        print("完整输入:")
        print(tokenizer.decode(
            batch["input_ids"][i][
                batch["attention_mask"][i] == 1
            ].tolist(),
            skip_special_tokens=False
        ))

        print("\n实际监督内容:")
        print(tokenizer.decode(
            target_ids.tolist(),
            skip_special_tokens=False
        ))

        print("监督 Token 数量:", target_ids.numel())


# ============================================
# 4. 主函数
# ============================================

def main():

    dataset = load_from_disk(str(CHAT_DATASET_PATH))

    tokenizer = load_tokenizer()

    train_loader, validation_loader = build_dataloaders(
        dataset,
        tokenizer
    )

    print("\n========== 训练集 ==========")
    inspect_batch(train_loader, tokenizer)

    print("\n========== 验证集 ==========")
    inspect_batch(validation_loader, tokenizer)


if __name__ == "__main__":
    main()