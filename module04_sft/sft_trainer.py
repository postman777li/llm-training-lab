# 先导入已有模块，沿用 Hugging Face 缓存配置
from sft_data_basics import MODEL_ID, SEED, load_tokenizer
from chat_template import CHAT_DATASET_PATH
from sft_collator import build_sft_collator

from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, set_seed
from trl import SFTConfig, SFTTrainer


OUTPUT_DIR = Path(r"E:\llm_training_outputs\qwen_sft")
FINAL_MODEL_DIR = OUTPUT_DIR / "final_model"


# ============================================
# 1. 加载模型
# ============================================

def load_model(tokenizer):

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        dtype=torch.float32
    )

    # 训练时关闭 KV Cache
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    return model


# ============================================
# 2. 构建训练配置
# ============================================

def build_sft_config(*, output_dir=OUTPUT_DIR, learning_rate=2e-5):

    use_cuda = torch.cuda.is_available()

    use_bf16 = (
        use_cuda and torch.cuda.is_bf16_supported()
    )

    return SFTConfig(
        output_dir=str(output_dir),

        # 训练规模
        max_steps=20,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,

        # 优化器与学习率
        optim="adamw_torch",
        learning_rate=learning_rate,
        weight_decay=0.01,
        warmup_steps=2,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,

        # 显存优化
        bf16=use_bf16,
        fp16=use_cuda and not use_bf16,
        gradient_checkpointing=True,

        # SFT 数据配置
        dataset_kwargs={
            "skip_prepare_dataset": True
        },
        remove_unused_columns=False,
        packing=False,

        # 日志与验证
        logging_steps=5,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=10,
        prediction_loss_only=True,
        report_to="none",

        # Checkpoint
        save_strategy="steps",
        save_steps=10,
        save_total_limit=1,

        # Windows 兼容与复现
        dataloader_num_workers=0,
        dataloader_pin_memory=use_cuda,
        seed=SEED
    )


# ============================================
# 3. 构建 SFTTrainer
# ============================================

def build_trainer(dataset, tokenizer):

    collator = build_sft_collator(tokenizer)

    model = load_model(tokenizer)

    args = build_sft_config()

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=collator
    )

    return trainer


# ============================================
# 4. 主函数
# ============================================

def main():

    set_seed(SEED)

    # 加载 Day 14 数据
    dataset = load_from_disk(
        str(CHAT_DATASET_PATH)
    )

    tokenizer = load_tokenizer()

    # 构建 Trainer
    trainer = build_trainer(dataset, tokenizer)

    # 正式训练前检查 Batch
    batch = next(iter(trainer.get_train_dataloader()))

    print("\n========== Batch ==========")

    for name, tensor in batch.items():
        print(name, tensor.shape)

    # 确认存在监督目标
    if not (batch["labels"][:, 1:] != -100).any().item():
        raise ValueError("Batch 没有有效监督目标")

    # 开始训练
    print("\n========== SFT Training ==========")

    train_result = trainer.train()

    # 验证
    metrics = trainer.evaluate()

    print("\n========== Evaluation ==========")
    print(metrics)

    # 恢复推理时的 KV Cache
    trainer.model.config.use_cache = True

    # 保存模型和 Tokenizer
    trainer.save_model(str(FINAL_MODEL_DIR))
    tokenizer.save_pretrained(str(FINAL_MODEL_DIR))

    # 保存训练指标和状态
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_metrics("eval", metrics)
    trainer.save_state()

    print("\n模型保存位置:", FINAL_MODEL_DIR)


if __name__ == "__main__":
    main()
