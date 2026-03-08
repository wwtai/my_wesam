import torch
import torch.nn.functional as F


def focal_loss_prob(pred, target, alpha=0.25, gamma=2.0, eps=1e-6):
    """
    概率形式的 Focal Loss (用于自训练/伪标签监督)

    pred: Tensor [N, 1, H, W]
        student 输出的概率(sigmoid 后)

    target: Tensor [N, 1, H, W]
        伪标签(anchor / teacher 预测结果)

    alpha: float
        正样本权重(缓解前景背景不平衡)

    gamma: float
        聚焦参数(降低简单实例的权重)

    eps: float
        稳定项，防止log(0)

    return: scalar Tensor
        批次平均的 focal loss
    """
    pred = pred.clamp(eps, 1 - eps)
    target = target.float()

    # 当前像素被正确分类的概率
    # target = 1 -> pt = pred
    # target = 0 -> pt = 1 - pred
    pt = torch.where(target > 0.5, pred, 1 - pred)

    # 类别平衡权重, 前景 alpha, 背景 1 - alpha
    w = torch.where(target > 0.5, alpha, 1 - alpha)

    # focal loss
    loss = -w * (1 - pt).pow(gamma) * pt.log()
    return loss.mean()


def dice_loss_prob(pred, target, eps=1e-6):
    """
    概率形式的 Dice Loss(区域重叠约束)

    pred: Tensor [N, 1, H, W]
        student 网络预测的概率 mask

    target: Tensor [N, 1, H, W]
        伪标签 mask (anchor / teacher)

    eps: float
        稳定项, 防止除0

    return: scalar Tensor
        批次平均Dice Loss
    """
    pred = pred.clamp(0, 1)
    target = target.float()

    # 2 * |A ∩ B|
    num = 2 * (pred * target).sum(dim=(1, 2, 3))
    # |A| + |B|
    den = (pred + target).sum(dim=(1, 2, 3)).clamp_min(eps)

    return (1 - num / den).mean()


def masked_avg_pool(featmap_chw, mask_1hw, eps=1e-6):
    """
    mask 平均池化
    - 从 feature map 中提取某个实例的全局表示
    - 用于 contrastive / prototype / alignment

    featmap_chw： Tensor [C, Hf, Wf]
        Image encoder 输出的特征图

    mask_1hw: Tensor [1, H, W]

    eps: float
        稳定项, 防止除0

    return： Tensor [C]
        实例级特征向量
    """
    C, Hf, Wf = featmap_chw.shape
    mask = F.interpolate(mask_1hw.unsqueeze(0), size=(Hf, Wf), mode="bilinear", align_corners=False)[0]  # [1,Hf,Wf]
    mask = mask.clamp(0, 1)
    wsum = mask.sum().clamp_min(eps)
    # mask 加权平均池化
    # vec[c] = sigma_(h, w)(F[c, h, w] * mask[h, w]) / sigma_(h, w)(mask[h, w])
    vec = (featmap_chw * mask).sum(dim=(1, 2)) / wsum
    return vec  # [C]


def info_nce(student_vecs, teacher_vecs, tau=0.1):
    """
    InfoNCE 实例级对比学习损失

    student_vecs: Tensor [N,C]
        student 网络提取的实例特征

    teacher_vecs: Tensor [N,C]
        teacher / anchor 网路提取的实例特征

    tau： float
        temperature 控制 softmax 平滑程度

    return： scalar Tensor
        InfoNCE loss
    """

    s = F.normalize(student_vecs, dim=1)
    t = F.normalize(teacher_vecs, dim=1)

    # 相似度矩阵
    logits = (s @ t.t()) / tau  # [N,N]
    # 正样本: 对角线
    labels = torch.arange(s.size(0), device=s.device)
    return F.cross_entropy(logits, labels)
