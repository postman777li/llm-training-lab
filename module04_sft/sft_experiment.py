# 复用 Day 13–16
from sft_data_basics import MODEL_ID, DATASET_PATH, load_tokenizer
from chat_template import CHAT_DATASET_PATH
from sft_collator import build_sft_collator
from sft_trainer import FINAL_MODEL_DIR, OUTPUT_DIR

import json
import math

import torch
import transformers
import datasets
import trl

from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_NEW_TOKENS = 128

NUM_CASES = 5

RESULTS_PATH = OUTPUT_DIR / "experiment_results.json"


# ============================================
# 1. 加载待评估模型
# ============================================

def load_eval_model(model_path):

    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        local_files_only=True,
        dtype=torch.float32
    )

    model = model.to(DEVICE)

    model.eval()

    return model


# ============================================
# 2. 计算 Validation Loss 和 PPL
# ============================================

@torch.inference_mode()
def evaluate_loss(model, loader):

    total_loss = 0.0
    total_tokens = 0

    for batch in loader:

        batch = {
            name: tensor.to(DEVICE)
            for name, tensor in batch.items()
        }

        # Shift 后真正参与 Loss 的目标数量
        num_tokens = (
            batch["labels"][:, 1:] != -100
        ).sum().item()

        if num_tokens == 0:
            continue

        outputs = model(**batch)

        total_loss += outputs.loss.item() * num_tokens
        total_tokens += num_tokens

    if total_tokens == 0:
        raise ValueError("验证集没有有效监督目标")

    avg_loss = total_loss / total_tokens

    if not math.isfinite(avg_loss):
        raise ValueError("验证 Loss 异常")

    return {
        "loss": avg_loss,
        "perplexity": math.exp(avg_loss),
        "num_tokens": total_tokens
    }


# ============================================
# 3. 模型生成回答
# ============================================

@torch.inference_mode()
def generate_answer(model, tokenizer, prompt):

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    ).to(DEVICE)

    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id
    )

    input_length = inputs["input_ids"].shape[1]

    new_ids = output_ids[0, input_length:]

    return tokenizer.decode(
        new_ids,
        skip_special_tokens=True
    )


# ============================================
# 4. 完整评估单个模型
# ============================================

def evaluate_model(model_path, tokenizer, loader, cases):

    print(f"\n========== 评估模型: {model_path} ==========")

    model = load_eval_model(model_path)

    metrics = evaluate_loss(model, loader)

    answers = []

    for sample in cases:

        answer = generate_answer(
            model,
            tokenizer,
            sample["prompt"]
        )

        answers.append(answer)

    print(metrics)

    # 释放当前模型占用的显存
    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "metrics": metrics,
        "answers": answers
    }


# ============================================
# 5. 主函数
# ============================================

def main():

    tokenizer = load_tokenizer()

    # Day 14：编码后的验证集
    chat_dataset = load_from_disk(
        str(CHAT_DATASET_PATH)
    )

    # Day 15：复用 SFT Collator
    loader = DataLoader(
        chat_dataset["validation"],
        batch_size=1,
        shuffle=False,
        collate_fn=build_sft_collator(tokenizer)
    )

    # Day 13：原始指令与标准回答
    raw_dataset = load_from_disk(
        str(DATASET_PATH)
    )

    validation = raw_dataset["validation"]

    # 固定评估案例
    cases = list(validation.select(
        range(min(NUM_CASES, len(validation)))
    ))

    # 微调前：原始 Qwen 模型
    before = evaluate_model(
        MODEL_ID,
        tokenizer,
        loader,
        cases
    )

    # 微调后：Day 16 保存的模型
    after = evaluate_model(
        FINAL_MODEL_DIR,
        tokenizer,
        loader,
        cases
    )

    comparisons = []

    for i, sample in enumerate(cases):

        result = {
            "prompt": sample["prompt"],
            "reference": sample["completion"],
            "before": before["answers"][i],
            "after": after["answers"][i]
        }

        comparisons.append(result)

        print(f"\n========== Case {i + 1} ==========")

        for key, value in result.items():
            print(f"\n{key}:\n{value}")

    results = {
        "base_model": MODEL_ID,
        "finetuned_model": str(FINAL_MODEL_DIR),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
            "trl": trl.__version__
        },
        "generation_config": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": False
        },
        "before": before["metrics"],
        "after": after["metrics"],
        "comparisons": comparisons
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n========== 实验总结 ==========")

    for key in ["loss", "perplexity"]:

        old = before["metrics"][key]
        new = after["metrics"][key]

        print(f"{key}: {old:.4f} -> {new:.4f}")

    print("实验结果保存位置:", RESULTS_PATH)


if __name__ == "__main__":
    main()