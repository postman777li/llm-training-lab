
import os

os.environ["HF_HOME"] = r"E:\huggingface"
os.environ["HF_DATASETS_CACHE"] = r"E:\huggingface\datasets"

import json
import math
from pathlib import Path

import torch
import transformers
import datasets
import accelerate

from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    set_seed
)

# 复用 Day 9
from language_modeling import MODEL_ID, load_tokenizer

# 复用 Day 11
from pretraining_data import DATASET_PATH, METADATA_PATH

# 复用 Day 8
from llm_data_pipeline import build_data_collator


# ============================================
# 1. 基本配置
# ============================================

SEED = 42

OUTPUT_DIR = Path(r"E:\llm_training_outputs\qwen_cpt")

FINAL_MODEL_DIR = OUTPUT_DIR / "final_model"


# ============================================
# 2. 加载预训练数据
# ============================================

def load_training_data(tokenizer):

    dataset = load_from_disk(str(DATASET_PATH))

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # 检查模型与数据配置是否匹配
    if (
        metadata["model_id"] != MODEL_ID
        or metadata["tokenizer_size"] != len(tokenizer)
        or metadata["eos_token_id"] != tokenizer.eos_token_id
    ):
        raise ValueError("模型、Tokenizer 与数据配置不匹配")

    for split in ("train", "validation"):
        if split not in dataset or len(dataset[split]) == 0:
            raise ValueError(f"{split} 数据集为空或不存在")

    print(dataset)

    return dataset, metadata


# ============================================
# 3. 构造训练参数
# ============================================

def build_training_args():

    use_cuda = torch.cuda.is_available()

    use_bf16 = (
        use_cuda and torch.cuda.is_bf16_supported()
    )

    return TrainingArguments(
        output_dir=str(OUTPUT_DIR),

        # 训练规模
        num_train_epochs=1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,

        # 优化器与学习率
        optim="adamw_torch",
        learning_rate=2e-5,
        weight_decay=0.01,
        warmup_steps=5,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,

        # 显存优化
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        gradient_checkpointing=True,

        # 日志与验证
        logging_steps=5,
        logging_first_step=True,
        eval_strategy="epoch",
        prediction_loss_only=True,
        report_to="none",

        # Checkpoint
        save_strategy="epoch",
        save_total_limit=1,


        # Windows 兼容性与复现
        dataloader_num_workers=0,
        dataloader_pin_memory=use_cuda,
        seed=SEED
    )


# ============================================
# 4. 模型评估
# ============================================

def evaluate_model(trainer):

    metrics = trainer.evaluate()
    loss = metrics["eval_loss"]

    if not math.isfinite(loss):
        raise RuntimeError("验证 Loss 出现异常")

    metrics["perplexity"] = math.exp(loss)

    return metrics


# ============================================
# 5. 完整训练流程
# ============================================

def main():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 加载 Tokenizer 与处理好的数据
    tokenizer = load_tokenizer()
    dataset, metadata = load_training_data(tokenizer)

    # 使用 FP32 参数初始化，由 Trainer 管理混合精度
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        dtype=torch.float32
    )

    if metadata["block_size"] > model.config.max_position_embeddings:
        raise ValueError("Block Size 超出模型上下文长度")

    # 训练时关闭 KV Cache
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    collator = build_data_collator(tokenizer)

    args = build_training_args()

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator
    )

    # 训练前评估
    print("\n========== 训练前评估 ==========")

    before = evaluate_model(trainer)

    # 正式训练
    print("\n========== 开始持续预训练 ==========")

    train_result = trainer.train()

    # 训练后评估
    print("\n========== 训练后评估 ==========")

    after = evaluate_model(trainer)

    # 恢复推理时的 KV Cache 配置
    model.config.use_cache = True

    # 保存最终模型、Tokenizer 和训练状态
    trainer.save_model(str(FINAL_MODEL_DIR))
    tokenizer.save_pretrained(str(FINAL_MODEL_DIR))
    trainer.save_state()

    # 保存实验结果与复现信息
    results = {
        "model_id": MODEL_ID,
        "data_metadata": metadata,
        "training_args": args.to_dict(),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "accelerate": accelerate.__version__
        },
        "before_training": before,
        "after_training": after,
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history
    }

    with open(
        OUTPUT_DIR / "experiment_results.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print("\n========== 实验结果 ==========")

    print(f"Loss: {before['eval_loss']:.4f} -> {after['eval_loss']:.4f}")
    print(f"PPL: {before['perplexity']:.4f} -> {after['perplexity']:.4f}")

    print("模型保存位置:", FINAL_MODEL_DIR)


if __name__ == "__main__":
    main()
