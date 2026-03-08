import torch
import torch.nn as nn

class LoRAQKV(nn.Module):
    """
    - 用 LoRA 方式增强原始 qkv 线性层
    - 原始 qkv 权重被冻结, 不参与训练
    - 仅训练两个低秩线性层(lora_down / lora_up)
    - 前向传播时: QKV = qkv(x) + (alpha / r) * lora_up(lora_down(x))
    - 从而实现低成本微调
    """
    def __init__(self, qkv: nn.Linear, r: int = 4, alpha: float = 1.0):
        """
        qkv: nn.Linear
            原始注意力层中的 qkv 投影
            输入维度 = embed_dim
            输出维度 = 3 * embed_dim

        r: int
            LoRA 的 rank
            决定 LoRA 的表达能力, 越小参数量越小约束强, 越大表达能力强, 容易过拟合

        alpha: float
            LoRA 缩放因子, 防止LoRA分支幅值过大
            实际生效的增量权重为：ΔW = (alpha / r) * (B @ A)
            A: lora_down, B: lora_up
        """
        super().__init__()
        self.qkv = qkv
        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.r)

        in_dim = qkv.in_features
        out_dim = qkv.out_features

        # 获取输入/输出维度
        self.lora_down = nn.Linear(in_dim, r, bias=False)
        self.lora_up = nn.Linear(r, out_dim, bias=False)

        # 初始化策略:
        #    - down: 小方差正态分布(打破对称)
        #    - up: 全 0 (保证初始等价于原模型)

        nn.init.normal_(self.lora_down.weight, std=0.01)
        nn.init.zeros_(self.lora_up.weight)

        # Freeze base qkv
        for p in self.qkv.parameters():
            p.requires_grad = False

    def forward(self, x):
        """
        前向传播

        x: Tensor [..., in_dim]
            Transformer block 中的 token embedding

        return: Tensor [..., out_dim]
            LoRA-enhanced QKV 投影结果

        """
        base = self.qkv(x)
        lora = self.lora_up(self.lora_down(x)) * self.scaling
        return base + lora
