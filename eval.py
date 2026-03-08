import os
import random
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from pycocotools.coco import COCO

from models.sam_wrapper import load_sam_vit_b
from models.inject_lora import inject_lora_into_sam_image_encoder


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def iou_binary(pred_bool_hw: torch.Tensor, gt_bool_hw: torch.Tensor, eps: float = 1e-6) -> float:
    inter = (pred_bool_hw & gt_bool_hw).float().sum()
    union = (pred_bool_hw | gt_bool_hw).float().sum()
    return float((inter + eps) / (union + eps))


class CocoQuickVal(Dataset):
    """
    输出：
      image_3hw: float32 [3,H,W] in [0,1]
      boxes_n4 : float32 [N,4] XYXY (原图坐标)
      gt_nhw   : bool    [N,H,W] GT 实例 mask
    """
    def __init__(self, img_dir, ann_file, img_ids, max_instances=3, min_box_area=10):
        self.img_dir = img_dir
        self.coco = COCO(ann_file)
        self.img_ids = img_ids
        self.max_instances = max_instances
        self.min_box_area = min_box_area

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        info = self.coco.loadImgs([img_id])[0]
        img_path = os.path.join(self.img_dir, info["file_name"])

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]

        ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)

        boxes, gts = [], []
        for a in anns:
            x, y, w, h = a["bbox"]  # XYWH
            if w * h < self.min_box_area:
                continue

            gt = self.coco.annToMask(a).astype(np.bool_)  # [H,W]
            if gt.sum() == 0:
                continue

            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W - 1, x + w), min(H - 1, y + h)
            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            gts.append(gt)
            if len(boxes) >= self.max_instances:
                break

        # 极少数图片无实例：占位，后面 eval 会跳过 GT=0 的
        if len(boxes) == 0:
            boxes = [[0, 0, W - 1, H - 1]]
            gts = [np.zeros((H, W), dtype=np.bool_)]

        image_3hw = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        boxes_n4 = torch.tensor(boxes, dtype=torch.float32)
        gt_nhw = torch.from_numpy(np.stack(gts, axis=0)).bool()
        return image_3hw, boxes_n4, gt_nhw


def collate_one(batch):
    return batch[0]  # batch_size=1


@torch.no_grad()
def sam_forward_official(sam, image_3hw, boxes_n4):
    """
    使用 SAM 官方 forward（自动处理 resize / pad / box 坐标映射）
    image_3hw: [3,H,W] float [0,1]
    boxes_n4 : [N,4] XYXY in 原图坐标
    return: masks [N,1,H,W] 0/1(float)
    """
    H, W = image_3hw.shape[-2], image_3hw.shape[-1]
    batched_input = [{
        "image": image_3hw,
        "boxes": boxes_n4,
        "original_size": (H, W),
    }]
    out = sam(batched_input, multimask_output=False)
    masks01 = out[0]["masks"]  # bool [N,1,H,W]
    return masks01.float()


@torch.no_grad()
def eval_one_lora_miou(
    sam_ckpt: str,
    lora_path: str,
    loader,
    device: str,
    r: int = 8,
    thr: float = 0.5,
):
    # 1) load base SAM
    sam = load_sam_vit_b(sam_ckpt, device=device)
    for p in sam.parameters():
        p.requires_grad = False

    # 2) inject LoRA first (must)
    inject_lora_into_sam_image_encoder(sam, r=r, alpha=1.0)
    sam.to(device).eval()

    # 3) load LoRA-only weights
    sd = torch.load(lora_path, map_location="cpu")
    missing, unexpected = sam.load_state_dict(sd, strict=False)
    print(f"[Load] {os.path.basename(lora_path)}  missing={len(missing)}  unexpected={len(unexpected)}")

    # 4) eval loop
    ious = []
    for (image_3hw, boxes_n4, gt_nhw) in loader:
        masks01 = sam_forward_official(sam, image_3hw.to(device), boxes_n4.to(device))  # [N,1,H,W]
        pred_nhw = (masks01[:, 0] > thr).cpu()  # bool

        for i in range(gt_nhw.shape[0]):
            if gt_nhw[i].sum() == 0:
                continue
            ious.append(iou_binary(pred_nhw[i], gt_nhw[i]))

    miou = float(np.mean(ious)) if len(ious) > 0 else 0.0
    std = float(np.std(ious)) if len(ious) > 0 else 0.0
    return miou, std, len(ious)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ====== COCO val2017 路径（你已经在用这个）======
    coco_img_dir = r"data/val2017"
    coco_ann = r"data/annotations/instances_val2017.json"

    # ====== SAM 权重 + 你的 LoRA 权重 ======
    sam_ckpt = r"sam_vit_b_01ec64.pth"
    lora_v1 = r"wesam_lora_v1.pth"
    lora_v2 = r"wesam_lora_v2.pth"
    # 如果你也想顺便对比 V4，就把下面取消注释：
    lora_v3 = r"wesam_lora_v3.pth"

    # ====== 快速验证设置 ======
    seed = 0
    num_images = 100
    max_instances = 3
    r = 8
    thr = 0.5

    set_seed(seed)

    coco = COCO(coco_ann)
    all_ids = list(coco.imgs.keys())
    random.shuffle(all_ids)
    img_ids = all_ids[:num_images]
    print(f"[QuickVal] seed={seed} images={len(img_ids)} max_instances={max_instances} thr={thr}")

    ds = CocoQuickVal(coco_img_dir, coco_ann, img_ids, max_instances=max_instances)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_one)

    miou_v1, std_v1, n1 = eval_one_lora_miou(sam_ckpt, lora_v1, loader, device=device, r=r, thr=thr)
    miou_v2, std_v2, n2 = eval_one_lora_miou(sam_ckpt, lora_v2, loader, device=device, r=r, thr=thr)
    miou_v3, std_v3, n3 = eval_one_lora_miou(sam_ckpt, lora_v3, loader, device=device, r=r, thr=thr)

    print("\n======= RESULT (val2017, box prompt, GT IoU) =======")
    print(f"V1 mIoU@{thr} = {miou_v1:.4f} (std={std_v1:.4f}, n={n1})")
    print(f"V2 mIoU@{thr} = {miou_v2:.4f} (std={std_v2:.4f}, n={n2})")
    print(f"V3 mIoU@{thr} = {miou_v3:.4f} (std={std_v3:.4f}, n={n3})")

    print(f"Delta (V2 - V1) = {miou_v2 - miou_v1:+.4f}")
    print(f"Delta (V3 - V1) = {miou_v3 - miou_v1:+.4f}")


if __name__ == "__main__":
    main()
