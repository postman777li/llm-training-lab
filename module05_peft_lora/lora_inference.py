# 复用 Day 21
from lora_training import FINAL_ADAPTER_DIR, OUTPUT_DIR

# 复用 Day 17
from sft_experiment import (
    load_eval_model,
    generate_answer,
    DEVICE
)

import torch
from transformers import AutoTokenizer
from peft import PeftConfig, PeftModel


MERGED_MODEL_DIR = OUTPUT_DIR / "merged_model"


# 1. 加载 LoRA 模型
def load_lora_model():

    config = PeftConfig.from_pretrained(
        str(FINAL_ADAPTER_DIR)
    )

    # 根据 Adapter 配置加载基础模型
    base_model = load_eval_model(
        config.base_model_name_or_path
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(FINAL_ADAPTER_DIR),
        local_files_only=True
    )

    # 加载训练完成的 Adapter
    model = PeftModel.from_pretrained(
        base_model,
        str(FINAL_ADAPTER_DIR),
        is_trainable=False
    )

    model.eval()

    return model, tokenizer


# 2. 获取最后一个位置的 Logits
@torch.inference_mode()
def get_logits(model, inputs):

    outputs = model(
        **inputs,
        use_cache=False
    )

    return outputs.logits[:, -1, :].cpu()


# 3. 主函数
def main():

    model, tokenizer = load_lora_model()

    prompt = "请简单解释什么是机器学习。"

    # 原始模型推理
    with model.disable_adapter():

        print("\n========== Base Model ==========")

        print(generate_answer(
            model, tokenizer, prompt
        ))

    # LoRA 模型推理
    print("\n========== LoRA Model ==========")

    print(generate_answer(
        model, tokenizer, prompt
    ))

    # 构造固定输入，用于验证合并结果
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(DEVICE)

    before_logits = get_logits(model, inputs)

    # 合并 LoRA 权重
    merged_model = model.merge_and_unload(
        safe_merge=True
    )

    merged_model.eval()

    # 验证合并前后的输出
    after_logits = get_logits(merged_model, inputs)

    consistent = torch.allclose(
        before_logits,
        after_logits,
        atol=1e-3,
        rtol=1e-4
    )

    print("\n合并前后 Logits 是否近似一致:", consistent)

    if not consistent:
        raise RuntimeError("合并前后输出误差异常")

    # 保存完整模型
    merged_model.save_pretrained(
        str(MERGED_MODEL_DIR)
    )

    tokenizer.save_pretrained(
        str(MERGED_MODEL_DIR)
    )

    print("\n完整模型保存位置:", MERGED_MODEL_DIR)


if __name__ == "__main__":
    main()