import torch


def pseudo_conf_weight(pseudo_prob: torch.Tensor, low=0.55, high=0.90):
    """
    根据伪标签概率计算像素级置信度权重(confidence weight)
    对于二分类概率:
        - 接近 0 或 1 -> 高置信度
        - 接近 0.5 -> 低置信度
    使用"距离 0.5 的远近" 作为置信度度量
    将置信度线性映射到 [0, 1] 区间, 作为损失权重

    pseudo_prob: Tensor [N, 1, H, W]
        anchor / teacher 预测得到的伪标签概率(取值0-1)

    low: float
        置信度下界, 小于该阈值的像素权重为 0

    high: float
        置信度上界
        大于该阈值的像素权重为 1
    """

    # 将概率映射为置信度
    conf = (pseudo_prob - 0.5).abs() * 2.0  # 0~1

    # 将 low / high 映射到同一置信度尺度
    lo = (low - 0.5) * 2.0
    hi = (high - 0.5) * 2.0

    # 线性归一化到 [0, 1]
    w = (conf - lo) / max(1e-6, (hi - lo))

    # 限制在 [0, 1] 防止越界
    return w.clamp(0.0, 1.0)


def focal_loss_prob_weighted(p: torch.Tensor, q: torch.Tensor, w: torch.Tensor,
                             alpha=0.25, gamma=2.0, eps=1e-6):
    """
    带置信度权重的 Focal Loss(概率形式)

    - 使用伪标签 q 作为 soft target
    - 使用置信度权重 w 对不同像素加权
    - 降低低置信度区域对梯度的影响
    - 结合 Focal Loss 抑制 简单样本


    p: Tensor [N, 1, H, W]
        student 网络预测的概率

    q: Tensor [N, 1, H, W]
        伪标签概率

    w: Tensor [N,1,H,W]=
        像素级置信度权重(0~1)

    alpha: float
        前景样本权重

    gamma: float
        Focal Loss 聚焦参数

    eps: float
        稳定项

    return: scalar Tensor
        加权后的 Focal Loss
    """
    p = p.clamp(eps, 1 - eps)
    # q 被当作 soft label
    ce = -(q * torch.log(p) + (1 - q) * torch.log(1 - p))
    # 预测正确的概率
    pt = torch.exp(-ce)
    # Focal Loss 核心项
    focal = (alpha * (1 - pt) ** gamma) * ce
    # 加权并归一化
    return (focal * w).sum() / (w.sum() + 1e-6)


def dice_loss_prob_weighted(p: torch.Tensor, q: torch.Tensor, w: torch.Tensor, eps=1e-6):
    """
    带置信度权重的 Soft Dice Loss

    - 在 mask级约束 student 与伪标签的一致性
    - 使用置信度权重抑制不可靠像素
    - 与 weight focal loss 形成互补

    p: Tensor [N, 1, H, W]
        student 预测概率

    q: Tensor [N, 1, H, W]
        伪标签概率

    w: Tensor [N, 1, H ,W]
        像素级置信度权重

    eps: float
        稳定项, 防止除0

    return: scalar Tensor
        加权 Soft Dice Loss
    """
    # 使用权重过滤低置信度区域
    p = p * w
    q = q * w
    # 系数计算
    # inter = |P ∩ Q|
    inter = (p * q).sum(dim=[2, 3])
    # denom = |P| + |Q|
    denom = (p + q).sum(dim=[2, 3]) + eps

    dice = 1 - (2 * inter + eps) / denom
    return dice.mean()
