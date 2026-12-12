import sys
from pathlib import Path

# 复用模块四
PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(PROJECT_ROOT / "module04_sft")
)

from sft_data_basics import load_tokenizer, SEED
from sft_trainer import load_model

from torch import nn
from transformers import set_seed
from peft import LoraConfig, TaskType, get_peft_model


# 1. 查看第一个 Transformer Block 的线性层
def inspect_linear_layers(model):

    print("\n========== Linear Layers ==========")

    for name, module in model.named_modules():

        if (
            isinstance(module, nn.Linear)
            and name.startswith("model.layers.0.")
        ):
            print(name, module.weight.shape)


# 2. 构建 LoRA 配置
def build_lora_config():

    return LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        bias="none",
        modules_to_save=None,
        fan_in_fan_out=False,
        task_type=TaskType.CAUSAL_LM
    )


# 3. 注入 LoRA
def inject_lora(model):

    config = build_lora_config()

    model = get_peft_model(model, config)

    model.print_trainable_parameters()

    return model


# 4. 主函数
def main():

    set_seed(SEED)

    # 复用 Day 16 的模型加载流程
    tokenizer = load_tokenizer()
    model = load_model(tokenizer)

    # 查看注入前的线性层
    inspect_linear_layers(model)

    # 注入 LoRA
    model = inject_lora(model)

    # 查看第一个 Transformer Block 的 Q 投影层
    q_proj = (
        model.get_base_model()
        .model.layers[0]
        .self_attn.q_proj
    )

    print("\n========== LoRA Layer ==========")

    print(q_proj)

    print(
        "原始 W 是否可训练:",
        q_proj.base_layer.weight.requires_grad
    )

    print(
        "A 矩阵:",
        q_proj.lora_A["default"].weight.shape
    )

    print(
        "B 矩阵:",
        q_proj.lora_B["default"].weight.shape
    )


if __name__ == "__main__":
    main()