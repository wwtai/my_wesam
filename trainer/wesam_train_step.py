import torch
import torchvision.transforms as T
from trainer.losses_improve import pseudo_conf_weight, focal_loss_prob_weighted, dice_loss_prob_weighted
from trainer.sam_train_forward import sam_forward_trainable
from trainer.losses import focal_loss_prob, dice_loss_prob, masked_avg_pool, info_nce


# weak/strong augmentation (simple + stable)
weak_tf = T.Compose([
    T.RandomHorizontalFlip(p=0.0),
])
strong_tf = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
])

def train_step_wesam(
    sam_anchor,
    sam_student,
    image_3hw,
    boxes_n4,
    sam_teacher=None,
    lambda_st=20.0,
    lambda_anchor=1.0,
    lambda_contrast=1.0,
    tau=0.1,
    version=1
):
    """
    WESAM 单步训练逻辑

    sam_anchor: 冻结的 SAM(产生伪标签，不更新)
    sam_student: 可训练的额 SAM(只训练LoRA)
    sam_teacher: 可选EMA teacher(version=2/4中启用)

    Loss:
        - Self-training loss (student vs anchor)
            focal loss + dice loss
        - Anchor consistency loss(可选)
            - student and anchor 输出一致性约束
        - Contrastive loss(实例级)
            使用 mask-guided pooling 的特征对齐

    return:
    total_loss: scalar Tensor
        总损失

    logs: dict
        用于记录各项损失
    """

    w = None
    logs = None
    loss_st = None

    device = next(sam_student.parameters()).device
    image_3hw = image_3hw.to(device)
    boxes_n4 = boxes_n4.to(device)

    # weak/strong views (keep simple to avoid CPU bottlenecks)
    img_w = weak_tf(image_3hw)
    img_s = strong_tf(image_3hw)

    if version == 1 or version == 2:
        # Anchor 前向(生成伪标签)
        with torch.no_grad():
            ma, Fa = sam_forward_trainable(sam_anchor, img_w, boxes_n4, return_feat=True)  # pseudo
    elif version == 3:
        with torch.no_grad():
            ma, Fa = sam_forward_trainable(sam_teacher, img_w, boxes_n4, return_feat=True)

    # student 前向(可训练)
    ms, Fs = sam_forward_trainable(sam_student, img_s, boxes_n4, return_feat=True)

    if version == 1 or version == 3:
        # 1) Self-training loss (student vs pseudo)
        loss_st = focal_loss_prob(ms, ma.detach()) + dice_loss_prob(ms, ma.detach())
    elif version == 2:
        # [IMPROVE] confidence-weighted self-training
        w = pseudo_conf_weight(ma.detach(), low=0.55, high=0.90)
        loss_st = focal_loss_prob_weighted(ms, ma.detach(), w) + dice_loss_prob_weighted(ms, ma.detach(), w)

    # Anchor consistency loss
    # L1约束: 防止 student 输出与 anchor 偏差过大
    loss_anc = (ms - ma.detach()).abs().mean()

    # Contrastive loss(实例级特征对齐)
    # 使用 anchor 的 mask 作为实例区域
    N = boxes_n4.shape[0]
    stu_vecs = []
    tea_vecs = []
    # teacher / anchor 特征不反向传播
    with torch.no_grad():
        # teacher features from anchor featmap (or anchor itself)
        Ft = Fa.detach()

    for i in range(N):
        # 对第i个实例做 mask-guided pooling
        vec_s = masked_avg_pool(Fs, ma[i], eps=1e-6)   # [C]
        vec_t = masked_avg_pool(Ft, ma[i], eps=1e-6)   # [C]
        stu_vecs.append(vec_s)
        tea_vecs.append(vec_t)

    stu_vecs = torch.stack(stu_vecs, dim=0)  # [N,C]
    tea_vecs = torch.stack(tea_vecs, dim=0)  # [N,C]

    # InfoNCE 对比学习损失
    loss_ctr = info_nce(stu_vecs, tea_vecs, tau=tau)

    total = lambda_st * loss_st + lambda_anchor * loss_anc + lambda_contrast * loss_ctr

    if version == 1 or version == 3:
        logs = {
            "st": float(loss_st.detach().cpu()),
            "anc": float(loss_anc.detach().cpu()),
            "ctr": float(loss_ctr.detach().cpu()),
            "N": int(N),
        }
    elif version == 2:
        logs = {
            "st": float(loss_st.detach().cpu()),
            "anc": float(loss_anc.detach().cpu()),
            "ctr": float(loss_ctr.detach().cpu()),
            "N": int(N),
            "w_mean": float(w.mean().detach().cpu()),
            "w_nonzero": float((w > 0).float().mean().detach().cpu()),
        }

    return total, logs
