import os

# 1. 环境配置
os.environ["HF_HOME"] = r"E:\huggingface"

os.environ["HF_DATASETS_CACHE"] = (
    r"E:\huggingface\datasets"
)

import torch
import torch.nn.functional as F

# 复用 Day 9
from language_modeling import (
    TEXTS,
    DEVICE,
    load_tokenizer,
    build_features,
    build_batch,
    validate_batch,
    load_model
)


IGNORE_INDEX = -100

# 2. 对齐 Logits 与 Labels
def shift_predictions(logits, labels):

    # 检查维度
    if logits.ndim != 3:
        raise ValueError(
            "Logits 必须为 [B, T, V]"
        )

    if labels.ndim != 2:
        raise ValueError(
            "Labels 必须为 [B, T]"
        )

    # 检查 Batch 和序列维度
    if logits.shape[:2] != labels.shape:
        raise ValueError(
            "Logits 与 Labels 的维度不匹配"
        )

    if labels.shape[1] < 2:
        raise ValueError(
            "序列长度至少为 2"
        )

    # 检查是否存在有效预测目标
    if not (labels[:, 1:] != IGNORE_INDEX).any().item():
        raise ValueError(
            "没有有效的预测目标"
        )

    # 删除最后一个位置的 Logits
    shift_logits = logits[:, :-1, :]

    # 删除第一个位置的 Labels
    shift_labels = labels[:, 1:]

    return shift_logits, shift_labels

# ============================================
# 3. 手动计算 Causal LM Loss
# ============================================

def compute_causal_lm_loss(logits, labels):

    shift_logits, shift_labels = (
        shift_predictions(logits, labels)
    )

    # 获取词表维度
    vocab_size = shift_logits.shape[-1]

    # 转换为 FP32，提高数值稳定性
    flat_logits = shift_logits.float().reshape(
        -1,
        vocab_size
    )

    # 将 Labels 展平
    flat_labels = shift_labels.reshape(-1)

    # 计算所有有效 Token 的平均 Loss
    loss = F.cross_entropy(
        flat_logits,
        flat_labels,
        ignore_index=IGNORE_INDEX,
        reduction="mean"
    )

    return loss


# ============================================
# 4. 计算每个 Token 的 Loss
# ============================================

def compute_token_losses(logits, labels):
    # shift_logits:  [B, T-1, V] = [2, 4, 100]
    # shift_labels:  [B, T-1]    = [2, 4]
    # flat_logits [8, 100]
    # flat_labels  [8]
    # token_losses shape [8]

    shift_logits, shift_labels = (
        shift_predictions(logits, labels)
    )

    vocab_size = shift_logits.shape[-1]

    flat_logits = shift_logits.float().reshape(
        -1,
        vocab_size
    )

    flat_labels = shift_labels.reshape(-1)

    # 不进行平均，保留每个 Token 的 Loss
    #一维的
    token_losses = F.cross_entropy(
        flat_logits,
        flat_labels,
        ignore_index=IGNORE_INDEX,
        reduction="none"
    )

    # 恢复 Batch 和序列维度
    # shift_labels:  [B, T-1] = [2, 4]
    token_losses = token_losses.reshape(
        shift_labels.shape
    )

    return token_losses, shift_labels

# ============================================
# 5. 对比 HF Loss 与手动 Loss
# ============================================

def compare_losses(hf_loss, manual_loss):

    print("\n========== Loss 一致性验证 ==========")

    hf_loss = hf_loss.float()

    manual_loss = manual_loss.float()

    # 检查 Loss 是否为有限数值
    if not torch.isfinite(hf_loss).item():

        raise RuntimeError(
            "Hugging Face Loss 出现异常"
        )

    if not torch.isfinite(manual_loss).item():

        raise RuntimeError(
            "手动计算的 Loss 出现异常"
        )

    # 计算绝对误差
    difference = (
        hf_loss - manual_loss
    ).abs().item()

    print("HF Loss:", hf_loss.item())

    print("Manual Loss:", manual_loss.item())

    print("绝对误差:", difference)

    # 判断是否在误差范围内一致
    is_close = torch.allclose(
        hf_loss,
        manual_loss,
        rtol=1e-5,
        atol=1e-5
    )

    if not is_close:

        raise RuntimeError(
            "手动 Loss 与 HF Loss 不一致"
        )

    print("Loss 一致性验证通过")

# ============================================
# 6. 分析每个 Token 的 Loss
# ============================================

def inspect_token_losses(
    token_losses,
    shift_labels,
    tokenizer
):

    print("\n========== Token Loss 分析 ==========")

    # 有效预测目标
    # shift_labels : [B, T-1]   (dtype = int64)
    # valid_mask    : [B, T-1]   (dtype = bool)   True=有效, False=ignore

    valid_mask = (
        shift_labels != IGNORE_INDEX
    )

#     token_losses = torch.tensor([
#     [0.5, 0.6, 0.7, 0.8],   # 样本0
#     [0.9, 0.0, 0.0, 0.0],   # 样本1，ignore 位是 0
# ])

# valid_mask = torch.tensor([
#     [ True,  True,  True,  True],
#     [ True, False, False, False],
# ])

#     valid_losses = tensor([0.5, 0.6, 0.7, 0.8, 0.9])
# # shape: [5]
    # 提取所有有效位置的 Loss
    valid_losses = token_losses[valid_mask]

    # 手动统计平均 Loss
    mean_loss = valid_losses.mean()

    # 困惑度
    perplexity = torch.exp(mean_loss)

    print(
        "有效预测目标数量:",
        valid_mask.sum().item()
    )

    print(
        "Loss 总和:",
        valid_losses.sum().item()
    )

    print(
        "平均 Token Loss:",
        mean_loss.item()
    )

    print(
        "Perplexity:",
        perplexity.item()
    )

    # 只观察第一条样本
    print("\n========== 第一条样本详情 ==========")

    for position in range(shift_labels.shape[1]):

        target_id = shift_labels[
            0, position
        ].item()

        # 忽略 Padding 目标
        if target_id == IGNORE_INDEX:

            continue

        target_text = tokenizer.decode(
            [target_id],
            skip_special_tokens=False
        )

        token_loss = token_losses[
            0, position
        ].item()

        # 根据 Loss 反推出正确 Token 的概率
        probability = torch.exp(
            -token_losses[0, position]
        ).item()

        print(
            f"位置 {position}: "
            f"目标={target_text!r}, "
            f"Loss={token_loss:.4f}, "
            f"概率={probability:.4%}"
        )

    return mean_loss

# ============================================
# 7. 完整 Loss 实验
# ============================================

@torch.no_grad()
def run_loss_experiment(
    model,
    batch,
    tokenizer
):

    print("\n========== 模型 Forward ==========")

    # 将 Batch 移动到模型所在设备
    batch = {
        name: tensor.to(DEVICE)
        for name, tensor in batch.items()
    }

    # Hugging Face 内部计算 Loss
    outputs = model(
        **batch,
        use_cache=False
    )

    logits = outputs.logits

    labels = batch["labels"]

    hf_loss = outputs.loss

    print("原始 Logits Shape:", logits.shape)

    print("原始 Labels Shape:", labels.shape)

    # 查看错位后的 Shape
    shift_logits, shift_labels = (
        shift_predictions(logits, labels)
    )

    print(
        "Shift Logits Shape:",
        shift_logits.shape
    )

    print(
        "Shift Labels Shape:",
        shift_labels.shape
    )

    # 手动计算 Loss
    manual_loss = compute_causal_lm_loss(
        logits,
        labels
    )

    # 验证 HF Loss 与手动 Loss
    compare_losses(
        hf_loss,
        manual_loss
    )

    # 获取每个 Token 的 Loss
    token_losses, shift_labels = (
        compute_token_losses(
            logits,
            labels
        )
    )

    print(
        "\nToken Loss Shape:",
        token_losses.shape
    )

    print("Token Loss:")

    print(token_losses)

    # 分析每个 Token 的 Loss
    mean_token_loss = inspect_token_losses(
        token_losses,
        shift_labels,
        tokenizer
    )

    # 验证逐 Token 计算的平均值
    compare_losses(
        hf_loss,
        mean_token_loss
    )

    print("\n全部 Loss 验证通过")

# ============================================
# 8. 主函数
# ============================================

def main():

    # Day 9：加载 Tokenizer
    tokenizer = load_tokenizer()

    # Day 9：文本编码
    features = build_features(
        TEXTS,
        tokenizer
    )

    # Day 9：构造训练 Batch
    batch = build_batch(
        features,
        tokenizer
    )

    # Day 9：验证训练数据
    validate_batch(
        batch,
        tokenizer
    )

    # Day 9：加载模型
    model = load_model()

    # Day 10：Loss 计算与验证
    run_loss_experiment(
        model,
        batch,
        tokenizer
    )


if __name__ == "__main__":

    main()
