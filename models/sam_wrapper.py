import torch
from segment_anything import sam_model_registry

def load_sam_vit_b(checkpoint_path: str, device: str = "cuda"):
    """
    加载 SAM ViT-B 版本模型

    checkpoint_path: str
        预训练权重文件路径

    return:
        SAM 实例
    """
    sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
    sam.to(device)
    return sam
