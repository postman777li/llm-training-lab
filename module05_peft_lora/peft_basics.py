import sys
from pathlib import Path

# 复用模块四的模型与缓存配置
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODULE04_DIR = PROJECT_ROOT / "module04_sft"

sys.path.insert(0, str(MODULE04_DIR))

from sft_data_basics import MODEL_ID

import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


# 1. 统计模型参数
def report_parameters(model, title):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen = total - trainable

    ratio = trainable / total * 100

    # FP32 + AdamW 参数相关存储估算
    weights_gb = total * 4 / 1e9
    gradients_gb = trainable * 4 / 1e9
    optimizer_gb = trainable * 8 / 1e9

    estimated_gb = (
        weights_gb
        + gradients_gb
        + optimizer_gb
    )

    print(f"\n========== {title} ==========")

    print(f"总参数量: {total:,}")
    print(f"可训练参数量: {trainable:,}")
    print(f"冻结参数量: {frozen:,}")
    print(f"可训练比例: {ratio:.4f}%")

    print(f"模型权重: {weights_gb:.4f} GB")
    print(f"梯度: {gradients_gb:.4f} GB")
    print(f"优化器状态: {optimizer_gb:.4f} GB")
    print(f"估算存储开销: {estimated_gb:.4f} GB")


# 2. 构建 PEFT 模型
def build_peft_model(model):

    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM"
    )

    return get_peft_model(model, config)


# 3. 主函数
def main():

    # 加载之前使用的原始 Qwen 模型
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        dtype=torch.float32
    )

    # 全参数微调
    report_parameters(
        model,
        "Full Fine-tuning"
    )

    # LoRA 参数高效微调
    model = build_peft_model(model)

    report_parameters(
        model,
        "LoRA Fine-tuning"
    )


if __name__ == "__main__":
    main()