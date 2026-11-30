import os

# 必须在导入 Hugging Face 相关库之前设置
os.environ["HF_HOME"] = r"E:\huggingface"

import torch

from transformers import(
    AutoConfig,
    AutoTokenizer,
    AutoModel,
    AutoModelForCausalLM
)

# 1. 基本配置
MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"
TEXT = "我喜欢人工智能"

# 2. 加载模型配置
def load_config():
    config=AutoConfig.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    print("\n========== 模型配置 ==========")

    print("配置类:", type(config).__name__)
    print("模型类型:", config.model_type)
    print("隐藏层维度:", config.hidden_size)
    print("Transformer层数:", config.num_hidden_layers)
    print("词表大小:", config.vocab_size)
    print("Attention头数:", config.num_attention_heads)
    print("KV头数:", config.num_key_value_heads)

    return config

# 3. 加载分词器
def load_tokenizer():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    print("\n========== 分词器 ==========")

    print("分词器类型:", type(tokenizer).__name__)

    inputs = tokenizer(
        TEXT,
        return_tensors="pt"
    )

    print("原始文本:", TEXT)
    print("Input IDs:", inputs["input_ids"])
    print("Attention Mask:", inputs["attention_mask"])
    print("Input Shape:", inputs["input_ids"].shape)

    return tokenizer, inputs


# 4. 统计模型参数量
def count_parameters(model):

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("总参数量:", f"{total_params:,}")
    print("参数规模:", f"{total_params / 1e6:.2f}M")



# 5. 加载 AutoModel
def inspect_base_model(inputs):

    print("\n========== AutoModel ==========")

    model = AutoModel.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    model.eval()

    print("实际模型类:", type(model).__name__)

    count_parameters(model)

    with torch.no_grad():

        outputs = model(**inputs)

    hidden_states = outputs.last_hidden_state

    print("Hidden States Shape:", hidden_states.shape)

    # 删除模型引用
    del model



# 6. 加载 AutoModelForCausalLM
def inspect_causal_lm(inputs):

    print("\n========== AutoModelForCausalLM ==========")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    model.eval()

    print("实际模型类:", type(model).__name__)

    count_parameters(model)

    print("LM Head:", model.lm_head)

    with torch.no_grad():

        outputs = model(**inputs)

    logits = outputs.logits

    print("Logits Shape:", logits.shape)

    del model


# from_config(config)：只根据配置创建模型结构，权重是随机初始化的，没有加载预训练参数。
# from_pretrained(model_id)：根据配置创建模型结构，并加载已经训练好的预训练权重。

# 7. 观察 from_config
def inspect_random_model(config):

    print("\n========== from_config ==========")

    # 为了减少内存占用
    # 这里只创建一个单层的随机初始化模型
    config.num_hidden_layers = 1

    model = AutoModelForCausalLM.from_config(
        config
    )

    print("实际模型类:", type(model).__name__)
    print("Transformer层数:", model.config.num_hidden_layers)

    count_parameters(model)

    print("该模型没有加载预训练权重")

    del model


# 8. 主函数
def main():

    config = load_config()

    tokenizer, inputs = load_tokenizer()

    inspect_base_model(inputs)

    inspect_causal_lm(inputs)

    inspect_random_model(config)


if __name__ == "__main__":
    main()

