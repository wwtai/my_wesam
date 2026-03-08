import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pycocotools.coco import COCO


class CocoMultiBoxDataset(Dataset):
    """
    Returns:
      image_3hw: float32 [3,H,W] in [0,1]
      masks_nhw: float32 [N,H,W] (placeholder),使用0占位,实际训练由SAM/student预测
      boxes_n4 : float32 [N,4] XYXY (original image coords)
    """
    def __init__(self, img_dir, ann_file, max_samples=300, max_instances=3, min_box_area=10, max_retry=120000):
        """
        img_dir: str
            数据集路径: 此项目中为"data/train2017"
        ann_file: str
            注释路径: 此项目中为"data/annotations/*.json"
        max_samples: int
            最多使用多少张图像(None则为全集)
        max_instances: int
            每张图像最多使用多少图例,(box prompt数量)
        min_box_area: int
            过滤小目标
        max_retry: int
            图像加载出现问题时最大尝试次数(用于使用子集训练时消除warning)
        """
        self.img_dir = img_dir
        self.coco = COCO(ann_file)

        self.img_ids = list(self.coco.imgs.keys())
        if max_samples is not None:
            self.img_ids = self.img_ids[:max_samples]

        self.max_instances = max_instances
        self.min_box_area = min_box_area
        self.max_retry = max_retry

    def __len__(self):
        return len(self.img_ids)

    def _load_valid_image(self, idx):
        """
        只加载有效的图像，防止使用子集训练时出现警告
        Returns: (img_rgb_uint8, img_id)
        """
        for _ in range(self.max_retry):
            img_id = self.img_ids[idx]
            info = self.coco.loadImgs([img_id])[0]
            file_name = info["file_name"]
            path = os.path.join(self.img_dir, file_name)

            # 避免 cv2.imread 触发 WARN
            if not os.path.exists(path):
                idx = np.random.randint(0, len(self.img_ids))
                continue

            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                # 将文件存在但解码失败（损坏等）跳过
                idx = np.random.randint(0, len(self.img_ids))
                continue

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img, img_id

        raise RuntimeError(
            f"Too many missing/corrupted images. "
            f"Checked {self.max_retry} tries. Please verify img_dir={self.img_dir}"
        )

    def __getitem__(self, idx):
        # 1) 加载合法图像
        img, img_id = self._load_valid_image(idx)

        H, W = img.shape[:2]

        # 2) 加载注释并生成box
        ann_ids = self.coco.getAnnIds(imgIds=[img_id], iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        for a in anns:
            x, y, w, h = a["bbox"]  # XYWH
            if w * h < self.min_box_area:
                continue
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(W - 1, x + w), min(H - 1, y + h)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])

        if len(boxes) == 0:
            boxes = [[0, 0, W - 1, H - 1]]

        boxes = boxes[: self.max_instances]
        N = len(boxes)

        # 3) 转为tensor
        image_3hw = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # [3,H,W]
        boxes_n4 = torch.tensor(boxes, dtype=torch.float32)                 # [N,4]
        masks_nhw = torch.zeros((N, H, W), dtype=torch.float32)             # placeholder

        return image_3hw, masks_nhw, boxes_n4
