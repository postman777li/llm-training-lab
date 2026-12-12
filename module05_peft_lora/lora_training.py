# 复用 Day 20，同时初始化跨模块导入路径
from lora_config import inject_lora

# 复用模块四
from sft_data_basics import load_tokenizer, SEED
from chat_template import CHAT_DATASET_PATH
from sft_collator import build_sft_collator
from sft_trainer import load_model, build_sft_config

from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import set_seed
from trl import SFTTrainer


OUTPUT_DIR = Path(
    r"E:\llm_training_outputs\qwen_lora"
)

FINAL_ADAPTER_DIR = OUTPUT_DIR / "final_adapter"


# 1. 构建 LoRA Trainer
def build_trainer(dataset, tokenizer):

    # Day 15：构建 Collator
    collator = build_sft_collator(tokenizer)

    # Day 16：加载原始模型
    model = load_model(tokenizer)

    # Day 20：注入 LoRA
    model = inject_lora(model)

    # 复用 Day 16 训练配置
    args = build_sft_config(
        output_dir=OUTPUT_DIR,
        learning_rate=1e-4
    )

    args.gradient_checkpointing_kwargs = {
        "use_reentrant": False
    }

    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=collator
    )


# 2. 主函数
def main():

    set_seed(SEED)

    # 加载 Day 14 保存的数据
    dataset = load_from_disk(
        str(CHAT_DATASET_PATH)
    )

    tokenizer = load_tokenizer()

    trainer = build_trainer(dataset, tokenizer)

    # 训练前检查是否存在有效监督目标
    batch = next(iter(trainer.get_train_dataloader()))

    if not (batch["labels"][:, 1:] != -100).any().item():
        raise ValueError("Batch 没有有效监督目标")

    device = trainer.args.device
    use_cuda = device.type == "cuda"

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    # LoRA 训练
    print("\n========== LoRA Training ==========")

    train_result = trainer.train()

    # 统计训练期间显存峰值
    if use_cuda:

        peak_memory = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

        train_result.metrics["peak_cuda_allocated_gib"] = peak_memory

        print(f"显存峰值: {peak_memory:.2f} GiB")

    # 验证模型
    metrics = trainer.evaluate()

    print("\n========== Evaluation ==========")
    print(metrics)

    # 保存 Adapter 与 Tokenizer
    trainer.model.config.use_cache = True

    trainer.save_model(str(FINAL_ADAPTER_DIR))

    tokenizer.save_pretrained(
        str(FINAL_ADAPTER_DIR)
    )

    # 保存实验指标
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_metrics("eval", metrics)
    trainer.save_state()

    print("\nAdapter 保存位置:", FINAL_ADAPTER_DIR)


if __name__ == "__main__":
    main()