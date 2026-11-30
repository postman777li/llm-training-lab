import os
# 设置 Hugging Face 的统一存储目录
os.environ["HF_HOME"] = r"E:\huggingface"

import json
from huggingface_hub import (
    HfApi,
    hf_hub_download,
    snapshot_download
)

# 1. 指定模型仓库
MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"

# 2. 查看远程模型仓库文件
def inspect_repository(repo_id):
    api=HfApi()
    files=api.list_repo_files(
        repo_id=repo_id
    )

    print("\n========== 模型仓库文件 ==========")
    for filename in files:
        print(filename)

# 3. 下载并读取模型配置
def inspect_config(repo_id):
    config_path=hf_hub_download(
        repo_id=repo_id,
        filename="config.json"
    )

    print("\n========== 配置文件路径 ==========")
    print(config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    print("\n========== 模型结构配置 ==========")

    print("模型类型:", config.get("model_type"))
    print("模型架构:", config.get("architectures"))
    print("词表大小:", config.get("vocab_size"))
    print("隐藏层维度:", config.get("hidden_size"))
    print("Transformer层数:", config.get("num_hidden_layers"))
    print("Attention头数:", config.get("num_attention_heads"))
    print("KV头数:", config.get("num_key_value_heads"))
    print("FFN中间维度:", config.get("intermediate_size"))

    return config

# 4. 下载模型文件
def download_model(repo_id):
    print("\n========== 模型结构配置 ==========")
    model_path=snapshot_download(
        repo_id=repo_id,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.md",
            "LICENSE"
        ]
    )

    print("\n========== 模型下载完成 ==========")
    print("本地模型目录:", model_path)

    return model_path

# 5. 主函数
def main():
    print("当前模型:", MODEL_ID)

    # 查看远程仓库
    inspect_repository(MODEL_ID)

    # 下载并查看配置文件
    inspect_config(MODEL_ID)

    # 下载模型权重、配置及分词器文件
    download_model(MODEL_ID)


if __name__ == "__main__":
    main()