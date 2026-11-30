import os

# Hugging Face 缓存统一放在 E 盘
os.environ["HF_HOME"] = r"E:\huggingface"

from transformers import AutoTokenizer

# 1. 基本配置
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
TEXT = "I love artificial intelligence"

# 2. 加载 Tokenizer
def load_tokenizer():
    tokenizer=AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    print("\n========== Tokenizer 信息 ==========")

    print("Tokenizer 类:", type(tokenizer).__name__)
    print("是否为 Fast Tokenizer:", tokenizer.is_fast)
    print("基础词表大小:", tokenizer.vocab_size)
    print("完整词表大小:", len(tokenizer))
    print("Padding 方向:", tokenizer.padding_side)

    # 查看底层分词算法
    if tokenizer.is_fast:
        print("底层分词算法:", tokenizer.backend_tokenizer.model)

    return tokenizer

# 3. 查看 Tokenizer 的分词过程
def inspect_tokens(tokenizer):
    print("\n========== Tokenization ==========")

    # 文本切分为 Token
    tokens=tokenizer.tokenize(TEXT)
    print("原始文本",TEXT)
    print("tokens",tokens)

    # Token 转换为 Token ID
    token_ids=tokenizer.convert_tokens_to_ids(tokens)
    print("Token IDs",token_ids)

    # 直接使用 encode 完成编码
    encoded_ids=tokenizer.encode(
        TEXT,
        add_special_tokens=False
    )
    print("Encode IDs:", encoded_ids)

    # Token ID 转换回 Token
    decoded_tokens = tokenizer.convert_ids_to_tokens(
        encoded_ids
    )
    print("还原 Tokens:", decoded_tokens)

    # Token ID 解码为文本
    decoded_text = tokenizer.decode(
        encoded_ids,
        skip_special_tokens=False
    )

    print("还原文本:", decoded_text)

    return encoded_ids

# 4. 查看特殊 Token
def inspect_special_tokens(tokenizer):

    print("\n========== Special Tokens ==========")

    print("特殊 Token 映射:")
    print(tokenizer.special_tokens_map)

    print("\n所有特殊 Token:")

    for token in tokenizer.all_special_tokens:

        token_id = tokenizer.convert_tokens_to_ids(token)

        print(
            f"Token: {token:<20} "
            f"ID: {token_id}"
        )

    print("\nBOS Token:", tokenizer.bos_token)
    print("EOS Token:", tokenizer.eos_token)
    print("PAD Token:", tokenizer.pad_token)
    print("UNK Token:", tokenizer.unk_token)

# 5. 批量编码、Padding 与 Truncation
def inspect_batch(tokenizer):

    print("\n========== Batch Encoding ==========")

    texts = [
        "我喜欢人工智能",
        "I am learning large language models"
    ]
    
    #inputs大概结构
#     {
#     "input_ids": tensor([
#         [101, 102, 103,   0,   0],
#         [201, 202, 203, 204, 205]
#     ]),

#     "attention_mask": tensor([
#         [1, 1, 1, 0, 0],
#         [1, 1, 1, 1, 1]
#     ])
# }
    inputs=tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=32,
        return_tensors="pt"
    )

    print("Input IDs:")
    print(inputs["input_ids"])

    print("\nAttention Mask:")
    print(inputs["attention_mask"])

    print("\nInput Shape:")
    print(inputs["input_ids"].shape)

    print("\nAttention Mask Shape:")
    print(inputs["attention_mask"].shape)

    # 分别解码 Batch 中的文本
    for ids in inputs["input_ids"]:
        decoded_text=tokenizer.decode(
            ids,
            skip_special_tokens=True
        )

        print(decoded_text)

# 6. 主函数
def main():

    tokenizer = load_tokenizer()

    inspect_tokens(tokenizer)

    inspect_special_tokens(tokenizer)

    inspect_batch(tokenizer)


if __name__ == "__main__":
    main()