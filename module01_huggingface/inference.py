
import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


# ============================================
# 1. 基本配置
# ============================================

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================
# 2. 加载模型与 Tokenizer
# ============================================

def load_model_and_tokenizer():
    print("当前设备:", DEVICE)
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    model = model.to(DEVICE)

    model.eval()

    print("模型加载完成")

    return model, tokenizer


# ============================================
# 3. 构建模型输入
# ============================================

def build_inputs(tokenizer, question):

    messages = [
        {
            "role": "system",
            "content": "你是一个专业的人工智能助手，请简洁准确地回答问题。"
        },
        {
            "role": "user",
            "content": question
        }
    ]

    # 将结构化消息转换为 Qwen 对话格式
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    print("\n========== Chat Template ==========")
    print(text)
    # 将文本转换为模型输入
    inputs = tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt"
    )
    # 将输入移动到模型所在设备
    inputs = inputs.to(DEVICE)

    print("\n========== 模型输入 ==========")
    print("Input IDs:", inputs["input_ids"])
    print("Input Shape:", inputs["input_ids"].shape)

    return inputs


# ============================================
# 4. 模型生成
# ============================================

def generate_response(model, tokenizer, inputs):

    with torch.inference_mode():

        output_ids = model.generate(
            **inputs,

            # 最大生成长度
            max_new_tokens=128,

            # 开启随机采样
            do_sample=True,

            # 采样策略
            temperature=0.7,
            top_k=50,
            top_p=0.9,

            # 重复惩罚
            repetition_penalty=1.1,

            # 开启 KV Cache
            use_cache=True
        )

    print("\n========== 生成结果 ==========")

    print("完整输出 Shape:", output_ids.shape)

    # 获取原始输入序列长度
    input_length = inputs["input_ids"].shape[1]

    # 去掉原始输入，只保留新增 Token
    new_ids = output_ids[:, input_length:]

    print("新增 Token IDs:", new_ids)

    print("新增 Token Shape:", new_ids.shape)

    # 将新增 Token 解码为文本
    response = tokenizer.decode(
        new_ids[0],
        skip_special_tokens=True
    )

    return response


# ============================================
# 5. 主函数
# ============================================

def main():

    model, tokenizer = load_model_and_tokenizer()

    question = "什么是 Transformer？"

    inputs = build_inputs(
        tokenizer,
        question
    )

    response = generate_response(
        model,
        tokenizer,
        inputs
    )

    print("\n========== 最终回答 ==========")

    print("用户:", question)
    print("助手:", response)


if __name__ == "__main__":
    main()
