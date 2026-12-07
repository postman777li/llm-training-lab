import os
import sys
from pathlib import Path

# ============================================
# 1. 环境配置
# ============================================

# 必须在导入 Hugging Face 相关库前设置
os.environ["HF_HOME"] = r"E:\huggingface"

os.environ["HF_DATASETS_CACHE"] = (
    r"E:\huggingface\datasets"
)

# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 兼容模块二现有的导入方式
MODULE02_DIR = PROJECT_ROOT / "module02_datasets"

sys.path.insert(0, str(MODULE02_DIR))


import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# 复用 Day 8 的代码
from llm_data_pipeline import (
    configure_tokenizer,
    build_data_collator
)


# ============================================
# 2. 基本配置
# ============================================

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

MAX_LENGTH = 128

TEXTS = [
    "我喜欢人工智能。",
    "Transformer是一种基于注意力机制的神经网络架构。"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================
# 3. 加载 Tokenizer
# ============================================
def load_tokenizer():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        local_files_only=True
    )

    # 复用 Day 8 的配置函数
    tokenizer = configure_tokenizer(tokenizer)

    if tokenizer.eos_token_id is None:

        raise ValueError(
            "Tokenizer 缺少 EOS Token"
        )
    return tokenizer


# ============================================
# 4. 构造语言模型训练样本
# ============================================

def build_features(texts, tokenizer):

    print("\n========== 构造训练样本 ==========")

    # 检查原始文本
    if not texts or any(
        not isinstance(text, str) or not text.strip()
        for text in texts
    ):

        raise ValueError(
            "训练文本不能为空"
        )

    # 批量 Tokenization
    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        padding=False,
        truncation=True,
        max_length=MAX_LENGTH - 1
    )

    features = []

    for ids in encoded["input_ids"]:

        # 确保样本至少包含一个正文 Token
        if not ids:

            raise ValueError(
                "样本编码后没有有效 Token"
            )

        # 手动添加 EOS
        ids = ids + [tokenizer.eos_token_id]

        features.append({
            "input_ids": ids
        })

    print("样本数量:", len(features))

    print("第一条样本:", features[0])

    return features


# ============================================
# 5. 构造训练 Batch
# ============================================

def build_batch(features, tokenizer):

    print("\n========== 构造训练 Batch ==========")

    # 复用 Day 8 的 Data Collator
    collator = build_data_collator(tokenizer)

    batch = collator(features)

    for name, tensor in batch.items():

        print(f"\n{name}:")

        print(tensor)

        print("Shape:", tensor.shape)

    return batch


# ============================================
# 6. 验证 Batch
# ============================================

def validate_batch(batch, tokenizer):

    print("\n========== 验证训练 Batch ==========")

    # 检查 Tensor 维度
    input_ids=batch["input_ids"]
    attention_mask=batch["attention_mask"]
    labels=batch["labels"]

    # 检查三个 Tensor 的 Shape
    if input_ids.ndim!=2:
        raise ValueError("input ids的维度必须是二维的Tensor")
    if not(
        input_ids.shape
        == attention_mask.shape
        == labels.shape
    ):
        raise ValueError("Batch中的Tensor shape不一样")

    # 有效位置与 Padding 位置
    valid_mask= attention_mask==1
    padding_mask= attention_mask==0

    # 有效 Token 的 Labels 应等于 Input IDs
    if not torch.equal(
        input_ids[valid_mask],
        labels[valid_mask]
    ):
        raise ValueError("有效位置的labels和input ids不一致")

    # Padding 位置的 Labels 必须为 -100
    if not torch.all(labels[padding_mask]==-100).item():
        raise ValueError(
            "Padding 位置没有正确设置 Loss Mask"
        )

    # 检查每条样本的最后一个有效 Token
    for row in range(input_ids.shape[0]):

        valid_ids = input_ids[row][valid_mask[row]]

        if len(valid_ids) < 2:

            raise ValueError(
                "样本至少需要两个 Token"
            )

        if valid_ids[-1].item() != tokenizer.eos_token_id:

            raise ValueError(
                "训练样本缺少结尾 EOS"
            )

    # Causal LM 实际参与 Loss 的目标数量
    target_count = (
        labels[:, 1:] != -100
    ).sum().item()

    if target_count == 0:

        raise ValueError(
            "Batch 中没有有效预测目标"
        )


    print("Tensor Shape 检查通过")
    print("Labels 检查通过")
    print("Padding Mask 检查通过")
    print("EOS 检查通过")
    print("有效预测目标数量:", target_count)


# ============================================
# 7. 查看 Next Token Prediction
# ============================================

def inspect_next_token_pairs(batch, tokenizer):

    print("\n========== Next Token Prediction ==========")

    # 只观察第一条样本
    input_ids = batch["input_ids"][0]

    labels = batch["labels"][0]

    # 当前 Token
    current_ids = input_ids[:-1]

    # 下一个 Token
    target_ids = labels[1:]

    for position in range(len(current_ids)):

        current_id = current_ids[position].item()

        target_id = target_ids[position].item()

        # 跳过不参与 Loss 的位置
        if target_id == -100:
            continue

        current_token = tokenizer.convert_ids_to_tokens(
            [current_id]
        )[0]
        target_token = tokenizer.convert_ids_to_tokens(
            [target_id]
        )[0]
        print(
            f"位置 {position}: "
            f"{current_token!r} ({current_id})"
            f" -> "
            f"{target_token!r} ({target_id})"
        )


# ============================================
# 8. 加载语言模型
# ============================================

def load_model():

    print("\n========== 加载 Causal LM ==========")

    # GPU 优先使用 BF16（如果支持）
    # 不支持 BF16 的 GPU 使用 FP16
    # CPU 使用 FP32
    if DEVICE.type == "cuda":

        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )

    else:

        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        local_files_only=True,
        torch_dtype=dtype
    )

    model = model.to(DEVICE)

    # 今天只进行 Forward 检查
    model.eval()

    print("模型类型:", type(model).__name__)

    print("运行设备:", DEVICE)

    print("模型精度:", dtype)

    print("词表维度:", model.config.vocab_size)

    return model


# ============================================
# 9. Forward 与预测结果验证
# ============================================

@torch.no_grad()
def forward_and_inspect(model, batch, tokenizer):

    print("\n========== 模型 Forward ==========")

    # 将所有 Tensor 移动到模型所在设备
    batch = {
        name: tensor.to(DEVICE)
        for name, tensor in batch.items()
    }

    # 模型内部自动完成 Labels 错位和 Loss 计算
    outputs = model(
        **batch,
        use_cache=False
    )

    logits = outputs.logits

    loss = outputs.loss

    print("Input IDs Shape:", batch["input_ids"].shape)

    print("Logits Shape:", logits.shape)

    print("Loss:", loss.item())

    # 检查模型输出 Shape
    expected_shape = (
        *batch["input_ids"].shape,
        model.config.vocab_size
    )

    if tuple(logits.shape) != expected_shape:

        raise ValueError(
            "Logits Shape 不符合预期"
        )

    # 检查 Loss 是否正常
    if not torch.isfinite(loss).item():

        raise RuntimeError(
            "检测到异常 Loss"
        )

    # 每个位置分数最高的 Token
    predicted_ids = logits.argmax(dim=-1)

    # 错位对齐预测结果和真实目标
    predicted_ids = predicted_ids[:, :-1]

    target_ids = batch["labels"][:, 1:]

    # 只统计有效预测目标
    valid_mask = target_ids != -100

    correct_count = (
        (predicted_ids == target_ids)
        & valid_mask
    ).sum().item()

    target_count = valid_mask.sum().item()

    accuracy = correct_count / target_count

    print("\n========== 预测统计 ==========")

    print("正确预测数量:", correct_count)

    print("有效预测数量:", target_count)

    print(f"Next Token Accuracy: {accuracy:.2%}")

    # 观察第一条样本的预测细节
    print("\n========== 第一条样本预测详情 ==========")

    for position in range(target_ids.shape[1]):

        target_id = target_ids[0, position].item()

        if target_id == -100:

            continue

        predicted_id = predicted_ids[0, position].item()

        predicted_text = tokenizer.decode(
            [predicted_id],
            skip_special_tokens=False
        )

        target_text = tokenizer.decode(
            [target_id],
            skip_special_tokens=False
        )

        print(
            f"位置 {position}: "
            f"预测={predicted_text!r}, "
            f"目标={target_text!r}"
        )

    print("\n模型 Forward 检查通过")


# ============================================
# 10. 主函数
# ============================================

def main():

    # 1. 加载 Tokenizer
    tokenizer = load_tokenizer()

    # 2. 原始文本 -> Token ID 样本
    features = build_features(
        TEXTS,
        tokenizer
    )

    # 3. 样本 -> 训练 Batch
    batch = build_batch(
        features,
        tokenizer
    )

    # 4. 检查训练数据是否合法
    validate_batch(
        batch,
        tokenizer
    )

    # 5. 观察 Next Token Prediction
    inspect_next_token_pairs(
        batch,
        tokenizer
    )

    # 6. 加载真实模型
    model = load_model()

    # 7. 执行 Forward
    forward_and_inspect(
        model,
        batch,
        tokenizer
    )


if __name__ == "__main__":

    main()
