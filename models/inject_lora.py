from models.lora import LoRAQKV

def inject_lora_into_sam_image_encoder(sam, r: int = 4, alpha: float = 1.0):
    """
    向 SAM 的 ViT Image Encoder 中注入 LoRA

    遍历 image encoder 中所有 Transformer blocks
    将每个 block 的注意力层中的 qkv 线性映射, 替换为 LoRAQKV 封装版本
    原始 qkv 权重被冻结
    仅训练 LoRA 的低秩参数

    sam: Segment Anything Model
        SAM的模型实例

    r: int
        LoRA 的 rank, 越小参数量越小约束强, 越大表达能力强, 容易过拟合

    alpha: float
        LoRA 的缩放系数
        实际注入权重为: W_eff = W + (alpha / r) * (B @ A)

    return: None
        本函数用于修改 SAM, 无返回值
    """
    cnt = 0
    for blk in sam.image_encoder.blocks:
        blk.attn.qkv = LoRAQKV(blk.attn.qkv, r=r, alpha=alpha)
        cnt += 1
    print(f"[LoRA] Injected into {cnt} ViT blocks")
