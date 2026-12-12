
import torch
from torch import nn


class LoRALinear(nn.Module):

    def __init__(self, base, r=8, alpha=16):
        super().__init__()

        # 冻结原始线性层
        self.base = base
        self.base.requires_grad_(False)

        self.scaling = alpha / r

        # A：降维
        self.A = nn.Linear(
            base.in_features,
            r,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype
        )

        # B：升维
        self.B = nn.Linear(
            r,
            base.out_features,
            bias=False,
            device=base.weight.device,
            dtype=base.weight.dtype
        )

        # A 使用 Linear 默认随机初始化
        # B 初始化为 0
        nn.init.zeros_(self.B.weight)

    def forward(self, x):

        original = self.base(x)
        delta = self.B(self.A(x))

        return original + self.scaling * delta


def main():

    torch.manual_seed(42)

    # 1. 构造基础模型
    base = nn.Linear(4, 3, bias=False)

    original_weight = base.weight.detach().clone()

    # 2. 构造一个已知的低秩学习目标
    x = torch.randn(128, 4)

    true_A = torch.tensor([[1., 2., 3., 4.]])
    true_B = torch.tensor([[1.], [2.], [3.]])

    with torch.no_grad():
        target = base(x) + (x @ true_A.T) @ true_B.T

    # 3. 注入 LoRA
    model = LoRALinear(base, r=1, alpha=1)

    print("W:", model.base.weight.shape)
    print("A:", model.A.weight.shape)
    print("B:", model.B.weight.shape)

    print(
        "初始化输出一致:",
        torch.allclose(model(x), base(x))
    )

    # 4. 只优化可训练参数
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters()
         if p.requires_grad),
        lr=0.03,
        weight_decay=0.0
    )

    loss_fn = nn.MSELoss()

    # 5. 训练 LoRA
    for step in range(300):

        optimizer.zero_grad()

        loss = loss_fn(model(x), target)
        loss.backward()

        if step == 0:
            print("初始 Loss:", loss.item())
            print("W 梯度:", base.weight.grad)
            print("A 梯度:", model.A.weight.grad)
            print("B 梯度:", model.B.weight.grad)

        optimizer.step()

    # 6. 验证训练结果
    with torch.no_grad():
        print("最终 Loss:", loss_fn(model(x), target).item())

        print(
            "原始权重未改变:",
            torch.equal(base.weight, original_weight)
        )


if __name__ == "__main__":
    main()
